//! HDF5 filter for the inviCodecs codecs.
//!
//! The crate serves two uses:
//!
//! - as a **dynamic plugin**: build the `cdylib` and put it in a folder of
//!   `HDF5_PLUGIN_PATH`. Any program that uses HDF5 1.10 or newer (h5py,
//!   MATLAB, h5dump...) then reads and writes the filter;
//! - **inside a program** that links HDF5 itself: [`register`] declares the
//!   filter under every identifier in [`FILTER_IDS`].
//!
//! It does not link HDF5: the few functions it needs are looked up in the
//! running process (or given with [`resolve_with`]).
//!
//! # Options of the filter
//!
//! `cd_values` as given by the writer: nothing, or `[1, codec]`, where codec
//! is 1 for inviCodec Raw (int16) or 2 for inviCodec Phase (float32). Without
//! options, int16 gets inviCodec Raw; float32 is refused, because inviCodec
//! Phase rounds the samples to 2^-13 rad and must be asked for. When the
//! dataset is created, the filter completes them to the six values of
//! [`options`].

mod host;

pub use host::{SYMBOLS, resolve_with};
pub use invicodecs;

use invicodecs::{Codec, chunk_info, phase, raw};
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Mutex;

/// Identifier of the filter in the files written.
///
/// **Interim**: 48213 comes from the range that The HDF Group leaves to
/// private use (32768 to 65535) and is not registered. When an official
/// identifier is assigned, this constant changes to it, and 48213 stays in
/// [`FILTER_IDS`] for ever: files written with it exist.
pub const FILTER_ID: c_int = 48213;

/// Every identifier this filter was ever written with, all to be read.
pub const FILTER_IDS: &[c_int] = &[FILTER_ID];

/// Identifier under which this build of the library presents itself as a
/// dynamic plugin.
///
/// HDF5 asks a plugin library for one identifier, so reading files of several
/// identifiers takes one library for each. `INVICODECS_PLUGIN_ID`, in the
/// environment of the build, sets it; [`FILTER_ID`] by default.
pub const PLUGIN_ID: c_int = match option_env!("INVICODECS_PLUGIN_ID") {
    None => FILTER_ID,
    Some(id) => parse_id(id),
};

/// First of the six options: version of their layout.
const OPTIONS_VERSION: c_uint = 1;

/// Number of options in a dataset.
const OPTIONS: usize = 6;

const fn parse_id(text: &str) -> c_int {
    let text = text.as_bytes();
    let mut id = 0;
    let mut i = 0;
    while i < text.len() {
        assert!(text[i].is_ascii_digit() && id < 100_000, "INVICODECS_PLUGIN_ID is not a number");
        id = id * 10 + (text[i] - b'0') as c_int;
        i += 1;
    }
    assert!(id >= 256 && id <= 65535, "INVICODECS_PLUGIN_ID must be from 256 to 65535");
    id
}

type CanApply = unsafe extern "C" fn(i64, i64, i64) -> c_int;
type SetLocal = unsafe extern "C" fn(i64, i64, i64) -> c_int;
type Filter = unsafe extern "C" fn(c_uint, usize, *const c_uint, usize, *mut usize, *mut *mut c_void) -> usize;

/// `H5Z_class2_t`, the description of a filter that `H5Zregister` takes.
#[repr(C)]
pub struct FilterClass {
    version: c_int,
    id: c_int,
    encoder_present: c_uint,
    decoder_present: c_uint,
    name: *const c_char,
    can_apply: Option<CanApply>,
    set_local: Option<SetLocal>,
    filter: Option<Filter>,
}

// SAFETY: the only pointer is to a constant string.
unsafe impl Sync for FilterClass {}

impl FilterClass {
    /// The filter under a given identifier.
    pub const fn new(id: c_int) -> Self {
        FilterClass {
            version: 1,
            id,
            encoder_present: 1,
            decoder_present: 1,
            name: c"inviCodecs DAS compression (github.com/invisensing-io/inviCodecs)".as_ptr(),
            can_apply: None,
            set_local: Some(set_local),
            filter: Some(filter),
        }
    }
}

/// Declares the filter to HDF5 under every identifier of [`FILTER_IDS`].
/// `h5z_register` is the `H5Zregister` of the program's HDF5. Returns false if
/// HDF5 refuses one of them.
///
/// # Safety
/// `h5z_register` must be `H5Zregister`, of HDF5 1.10 or newer.
pub unsafe fn register(h5z_register: unsafe extern "C" fn(*const c_void) -> c_int) -> bool {
    FILTER_IDS.iter().all(|&id| {
        let class = FilterClass::new(id);
        // SAFETY: HDF5 copies the class; the name in it is a constant.
        unsafe { h5z_register((&raw const class).cast()) >= 0 }
    })
}

/// The options of a dataset whose chunks have `rows` lines of `cols` samples:
/// version of the options, codec, bytes per sample, HDF5 class of the samples
/// (0 integer, 1 float), `rows`, `cols`. `None` if a chunk cannot have this
/// shape.
///
/// The filter works them out itself when a dataset is created through HDF5.
/// The decoder requires them: they bound the memory a chunk can ask for.
pub fn options(codec: Codec, rows: usize, cols: usize) -> Option<[c_uint; OPTIONS]> {
    let samples = rows.checked_mul(cols)?;
    if !(1..=invicodecs::MAX_SAMPLES).contains(&samples) {
        return None;
    }
    let class = c_uint::from(codec == Codec::Phase);
    Some([OPTIONS_VERSION, codec as c_uint, codec.sample_size() as c_uint, class, rows as c_uint, cols as c_uint])
}

/// The codec and the shape of the chunks, from the options of a dataset.
fn parse_options(values: &[c_uint]) -> Result<(Codec, usize, usize), Failure> {
    let &[version, codec, _, _, rows, cols, ..] = values else {
        return Err(Failure::Text(c"inviCodecs: options missing from the dataset"));
    };
    if version != OPTIONS_VERSION {
        return Err(Failure::Text(c"inviCodecs: options written by a newer version of the filter: update it"));
    }
    let codec = u8::try_from(codec).ok().and_then(Codec::from_id);
    let codec = codec.ok_or(Failure::Text(c"inviCodecs: unknown codec: update the filter"))?;
    let (rows, cols) = (rows as usize, cols as usize);
    match options(codec, rows, cols) {
        Some(expected) if expected == values[..OPTIONS] => Ok((codec, rows, cols)),
        _ => Err(Failure::Text(c"inviCodecs: inconsistent options in the dataset")),
    }
}

enum Failure {
    Text(&'static CStr),
    Codec(invicodecs::Error),
}

impl From<invicodecs::Error> for Failure {
    fn from(e: invicodecs::Error) -> Self {
        Failure::Codec(e)
    }
}

impl Failure {
    /// Adds the reason to the error stack of HDF5, if it can be reached.
    fn report(self) {
        match self {
            Failure::Text(text) => host::push_error(text),
            Failure::Codec(e) => {
                if let Ok(text) = std::ffi::CString::new(format!("inviCodecs: {e}")) {
                    host::push_error(&text);
                }
            }
        }
    }
}

/// Called by HDF5 when a dataset is created: checks its type and its chunks,
/// and completes the options.
unsafe extern "C" fn set_local(dcpl: i64, dtype: i64, _space: i64) -> c_int {
    let done = catch_unwind(|| host::complete_options(dcpl, dtype));
    match done {
        Ok(Ok(())) => 1,
        Ok(Err(e)) => {
            e.report();
            -1
        }
        Err(_) => -1,
    }
}

const FLAG_REVERSE: c_uint = 0x0100;

/// Called by HDF5 for each chunk. Returns the size of the result, and 0 for a
/// failure.
unsafe extern "C" fn filter(
    flags: c_uint,
    n_values: usize,
    values: *const c_uint,
    bytes: usize,
    capacity: *mut usize,
    buffer: *mut *mut c_void,
) -> usize {
    let run = || -> Result<usize, Failure> {
        // SAFETY: HDF5 gives `n_values` options and `bytes` bytes, in a buffer
        // it lets the filter free and replace.
        let (values, input) = unsafe {
            if values.is_null() || buffer.is_null() || (*buffer).is_null() || capacity.is_null() {
                return Err(Failure::Text(c"inviCodecs: called without data"));
            }
            (std::slice::from_raw_parts(values, n_values), std::slice::from_raw_parts((*buffer).cast::<u8>(), bytes))
        };
        let (codec, rows, cols) = parse_options(values)?;
        let mut output = with_codecs(rows * cols, |codecs| {
            if flags & FLAG_REVERSE != 0 {
                codecs.decode(input, codec, rows, cols)
            } else {
                codecs.encode(input, codec, rows, cols)
            }
        })?;
        let len = output.len();
        // SAFETY: `*buffer` came from HDF5's allocator, and so does `output`;
        // `input` is not used any more.
        unsafe {
            host::free(*buffer);
            *buffer = output.take();
            *capacity = len;
        }
        Ok(len)
    };
    // A panic must not cross into HDF5. The codecs in use are dropped by it.
    match catch_unwind(AssertUnwindSafe(run)) {
        Ok(Ok(len)) => len,
        Ok(Err(e)) => {
            e.report();
            0
        }
        Err(_) => 0,
    }
}

/// The codecs and their buffers, kept from one chunk to the next.
#[derive(Default)]
struct Codecs {
    raw_encoder: raw::Encoder,
    raw_decoder: raw::Decoder,
    phase_encoder: phase::Encoder,
    phase_decoder: phase::Decoder,
    chunk: Vec<u8>,
    ints: Vec<i16>,
    floats: Vec<f32>,
}

/// Codecs not in use. A static rather than a thread local: threads that end
/// after the plugin is unloaded have nothing left to run in it.
static IDLE: Mutex<Vec<Codecs>> = Mutex::new(Vec::new());

/// Above this many samples the buffers go back to the system after each chunk.
const KEEP_SAMPLES: usize = 1 << 24;
/// Most codecs kept.
const KEEP_CODECS: usize = 16;

fn with_codecs<R>(samples: usize, f: impl FnOnce(&mut Codecs) -> R) -> R {
    let idle = || IDLE.lock().unwrap_or_else(|e| e.into_inner());
    let mut codecs = idle().pop().unwrap_or_default();
    let result = f(&mut codecs);
    if samples <= KEEP_SAMPLES {
        let mut idle = idle();
        if idle.len() < KEEP_CODECS {
            idle.push(codecs);
        }
    }
    result
}

impl Codecs {
    fn encode(&mut self, input: &[u8], codec: Codec, rows: usize, cols: usize) -> Result<host::Buffer, Failure> {
        const SIZE: Failure = Failure::Text(c"inviCodecs: the chunk has not the size the options say");
        if input.len() != rows * cols * codec.sample_size() {
            return Err(SIZE);
        }
        match codec {
            Codec::Raw => {
                // SAFETY: any bytes are valid samples.
                let samples = match unsafe { input.align_to::<i16>() } {
                    ([], samples, []) => samples,
                    _ => {
                        self.ints.clear();
                        self.ints.extend(input.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])));
                        &self.ints
                    }
                };
                self.raw_encoder.encode(samples, rows, cols, &mut self.chunk)?;
            }
            Codec::Phase => {
                // SAFETY: any bytes are valid samples.
                let samples = match unsafe { input.align_to::<f32>() } {
                    ([], samples, []) => samples,
                    _ => {
                        self.floats.clear();
                        self.floats.extend(input.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])));
                        &self.floats
                    }
                };
                self.phase_encoder.encode(samples, rows, cols, &mut self.chunk)?;
            }
        }
        let mut output = host::Buffer::new(self.chunk.len())?;
        output.bytes().copy_from_slice(&self.chunk);
        Ok(output)
    }

    fn decode(&mut self, chunk: &[u8], codec: Codec, rows: usize, cols: usize) -> Result<host::Buffer, Failure> {
        // Nothing is allocated before the chunk agrees with its dataset. The
        // identifier of the filter proves nothing (it is not registered): the
        // first bytes of the chunk do.
        let info = chunk_info(chunk)?;
        if (info.codec, info.rows, info.cols) != (codec, rows, cols) {
            return Err(Failure::Text(c"inviCodecs: the chunk has not the codec or the shape of its dataset"));
        }
        let mut output = host::Buffer::new(info.decoded_len())?;
        match codec {
            Codec::Raw => self.raw_decoder.decode(chunk, output.samples())?,
            Codec::Phase => self.phase_decoder.decode(chunk, output.samples())?,
        };
        Ok(output)
    }
}

#[cfg(feature = "plugin")]
static PLUGIN: FilterClass = FilterClass::new(PLUGIN_ID);

/// `H5PL_TYPE_FILTER`.
#[cfg(feature = "plugin")]
#[unsafe(no_mangle)]
pub extern "C" fn H5PLget_plugin_type() -> c_int {
    0
}

/// The filter class HDF5 registers when it loads the plugin.
#[cfg(feature = "plugin")]
#[unsafe(no_mangle)]
pub extern "C" fn H5PLget_plugin_info() -> *const c_void {
    (&raw const PLUGIN).cast()
}

#[cfg(test)]
mod tests;
