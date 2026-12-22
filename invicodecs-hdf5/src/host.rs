//! What the filter needs from the HDF5 library that calls it, found in the
//! running process: the filter is not linked with HDF5, whose name and version
//! differ from one program to the next.

use crate::{Failure, OPTIONS, OPTIONS_VERSION, options};
use invicodecs::Codec;
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::mem::transmute;
use std::ptr::null;
use std::sync::OnceLock;

/// Functions of HDF5 the filter uses. The last ones, `H5E*`, only carry the
/// reason of a failure into the error stack.
pub const SYMBOLS: [&CStr; 14] = [
    c"H5allocate_memory",
    c"H5free_memory",
    c"H5Pget_nfilters",
    c"H5Pget_filter2",
    c"H5Pmodify_filter",
    c"H5Pget_chunk",
    c"H5Tget_class",
    c"H5Tget_size",
    c"H5Tget_order",
    c"H5Tget_sign",
    c"H5Epush2",
    c"H5E_ERR_CLS_g",
    c"H5E_PLINE_g",
    c"H5E_CANTFILTER_g",
];

type Allocate = unsafe extern "C" fn(usize, bool) -> *mut c_void;
type Free = unsafe extern "C" fn(*mut c_void) -> c_int;
type GetFilter =
    unsafe extern "C" fn(i64, c_uint, *mut c_uint, *mut usize, *mut c_uint, usize, *mut c_char, *mut c_uint) -> c_int;
type ModifyFilter = unsafe extern "C" fn(i64, c_int, c_uint, usize, *const c_uint) -> c_int;
type GetChunk = unsafe extern "C" fn(i64, c_int, *mut u64) -> c_int;
/// A property of a type or of a list of filters.
type OfType = unsafe extern "C" fn(i64) -> c_int;
type SizeOfType = unsafe extern "C" fn(i64) -> usize;
type Push = unsafe extern "C" fn(i64, *const c_char, *const c_char, c_uint, i64, i64, i64, *const c_char, ...) -> c_int;

/// The functions of one HDF5 library.
#[derive(Clone, Copy)]
struct Hdf5 {
    allocate: Allocate,
    free: Free,
    count_filters: OfType,
    get_filter: GetFilter,
    modify_filter: ModifyFilter,
    get_chunk: GetChunk,
    class: OfType,
    size: SizeOfType,
    order: OfType,
    sign: OfType,
    errors: Option<Errors>,
}

#[derive(Clone, Copy)]
struct Errors {
    push: Push,
    class: *const i64,
    major: *const i64,
    minor: *const i64,
}

// SAFETY: pointers to functions and to globals of HDF5, which any thread may
// use under HDF5's own rules.
unsafe impl Send for Hdf5 {}
// SAFETY: as above.
unsafe impl Sync for Hdf5 {}

impl Hdf5 {
    /// The library in which `find` finds the symbols; `None` if one of the
    /// functions is missing.
    fn from(find: impl Fn(&CStr) -> *const c_void) -> Option<Hdf5> {
        let get = |i: usize| Some(find(SYMBOLS[i])).filter(|p| !p.is_null());
        // SAFETY: the types are those of HDF5 1.10 and newer for these names.
        // `hid_t` has 64 bits there; enumerations are passed as int, and
        // `hbool_t` is a C99 bool.
        unsafe {
            let errors = match (get(10), get(11), get(12), get(13)) {
                (Some(push), Some(class), Some(major), Some(minor)) => Some(Errors {
                    push: transmute::<*const c_void, Push>(push),
                    class: class.cast(),
                    major: major.cast(),
                    minor: minor.cast(),
                }),
                _ => None,
            };
            Some(Hdf5 {
                allocate: transmute::<*const c_void, Allocate>(get(0)?),
                free: transmute::<*const c_void, Free>(get(1)?),
                count_filters: transmute::<*const c_void, OfType>(get(2)?),
                get_filter: transmute::<*const c_void, GetFilter>(get(3)?),
                modify_filter: transmute::<*const c_void, ModifyFilter>(get(4)?),
                get_chunk: transmute::<*const c_void, GetChunk>(get(5)?),
                class: transmute::<*const c_void, OfType>(get(6)?),
                size: transmute::<*const c_void, SizeOfType>(get(7)?),
                order: transmute::<*const c_void, OfType>(get(8)?),
                sign: transmute::<*const c_void, OfType>(get(9)?),
                errors,
            })
        }
    }
}

static LIBRARY: OnceLock<Hdf5> = OnceLock::new();

/// Gives the filter the functions of HDF5 instead of letting it look for them:
/// for a program that contains HDF5 without exporting its symbols (a static
/// link). `find` returns the address of each of [`SYMBOLS`], or null; those
/// that start with `H5E` are optional. Returns false if a function is missing
/// or if the filter has already chosen a library.
///
/// # Safety
/// The addresses must be those of the functions and variables of that name in
/// the HDF5, 1.10 or newer, that calls the filter.
pub unsafe fn resolve_with(find: impl Fn(&CStr) -> *const c_void) -> bool {
    Hdf5::from(find).is_some_and(|h| LIBRARY.set(h).is_ok())
}

/// The library in use, if there is one, for its allocator and its errors.
fn library() -> Option<&'static Hdf5> {
    if let Some(h) = LIBRARY.get() {
        return Some(h);
    }
    let found = process::libraries(&mut |h| Some(h))?;
    Some(LIBRARY.get_or_init(|| found))
}

/// Completes the options of the filter in a dataset creation property list.
pub(crate) fn complete_options(dcpl: i64, dtype: i64) -> Result<(), Failure> {
    // Of several HDF5 in one process, the caller is the one that knows our
    // filter in this property list.
    let of = |h: Hdf5| own_filter(&h, dcpl).map(|found| (h, found));
    let known = LIBRARY.get().copied().and_then(of).or_else(|| process::libraries(&mut |h| of(h)));
    let Some((h, own)) = known else {
        return Err(Failure::Text(c"inviCodecs: the functions of HDF5 were not found in this program"));
    };
    let _ = LIBRARY.set(h);
    if !own.first {
        // After a shuffle, say, inviCodec Phase would round meaningless numbers.
        return Err(Failure::Text(c"inviCodecs: must be the first filter of the dataset (no shuffle before it)"));
    }

    // SAFETY: `dtype` and `dcpl` come from the HDF5 `h`.
    let (class, size, order) = unsafe { ((h.class)(dtype), (h.size)(dtype), (h.order)(dtype)) };
    const LITTLE_ENDIAN: c_int = 0;
    // SAFETY: as above.
    let signed = class == 0 && unsafe { (h.sign)(dtype) } == 1;
    let codec = match (own.options.as_slice(), class, size) {
        (_, 0, 2) if !signed => return Err(Failure::Text(c"inviCodecs: inviCodec Raw takes signed integers only")),
        (_, _, _) if order != LITTLE_ENDIAN => {
            return Err(Failure::Text(c"inviCodecs: the samples must be little-endian"));
        }
        ([], 0, 2) | ([OPTIONS_VERSION, 1, ..], 0, 2) => Codec::Raw,
        ([OPTIONS_VERSION, 2, ..], 1, 4) => Codec::Phase,
        ([], 1, 4) => {
            return Err(Failure::Text(
                c"inviCodecs: inviCodec Phase rounds float32 phase to 2^-13 rad: ask for it with the options (1, 2)",
            ));
        }
        _ => {
            return Err(Failure::Text(
                c"inviCodecs: the options are (1, 1) for int16 samples or (1, 2) for float32 phase",
            ));
        }
    };

    let mut dims = [0u64; 32];
    // SAFETY: HDF5 has at most 32 dimensions, the room it is told about.
    let rank = unsafe { (h.get_chunk)(dcpl, dims.len() as c_int, dims.as_mut_ptr()) };
    const SHAPE: Failure = Failure::Text(c"inviCodecs: the dataset needs chunks of at most 2^28 samples");
    let dims = dims.get(..usize::try_from(rank).map_err(|_| SHAPE)?).ok_or(SHAPE)?;
    // Lines of samples along the last axis, whatever the number of axes.
    let (&cols, rows) = dims.split_last().ok_or(SHAPE)?;
    let rows = rows.iter().try_fold(1u64, |a, &d| a.checked_mul(d)).ok_or(SHAPE)?;
    let values = usize::try_from(rows).ok().zip(usize::try_from(cols).ok());
    let values = values.and_then(|(rows, cols)| options(codec, rows, cols)).ok_or(SHAPE)?;
    // SAFETY: `values` holds the number of options given.
    if unsafe { (h.modify_filter)(dcpl, own.id, own.flags, values.len(), values.as_ptr()) } < 0 {
        return Err(Failure::Text(c"inviCodecs: HDF5 refused the options"));
    }
    Ok(())
}

/// Our filter in a property list.
struct Own {
    id: c_int,
    flags: c_uint,
    options: Vec<c_uint>,
    /// Whether it is the first filter, the one that gets the samples.
    first: bool,
}

/// Finds our filter in a property list, if the library `h` knows the list.
fn own_filter(h: &Hdf5, dcpl: i64) -> Option<Own> {
    // SAFETY: at worst a number that is not a property list of `h`: an error.
    let count = unsafe { (h.count_filters)(dcpl) };
    (0..count.max(0) as c_uint).find_map(|i| {
        let (mut flags, mut n, mut values) = (0, OPTIONS, [0; OPTIONS]);
        // SAFETY: room for `n` options and no name asked for; the last
        // argument may be null.
        let id = unsafe {
            (h.get_filter)(
                dcpl,
                i,
                &mut flags,
                &mut n,
                values.as_mut_ptr(),
                0,
                null::<c_char>().cast_mut(),
                null::<c_uint>().cast_mut(),
            )
        };
        let ours = id == crate::PLUGIN_ID || crate::FILTER_IDS.contains(&id);
        ours.then(|| Own { id, flags, options: values[..n.min(OPTIONS)].to_vec(), first: i == 0 })
    })
}

/// Memory from the allocator of HDF5, which will free it.
pub(crate) struct Buffer {
    data: *mut c_void,
    len: usize,
}

impl Buffer {
    /// `len` bytes, all zero.
    pub(crate) fn new(len: usize) -> Result<Buffer, Failure> {
        // SAFETY: an allocation of `len` bytes, cleared.
        let data = unsafe {
            match library() {
                Some(h) => (h.allocate)(len, true),
                None => process::calloc(len.max(1), 1),
            }
        };
        if data.is_null() { Err(Failure::Text(c"inviCodecs: out of memory")) } else { Ok(Buffer { data, len }) }
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: `len` initialised bytes that this buffer owns.
        unsafe { std::slice::from_raw_parts_mut(self.data.cast(), self.len) }
    }

    /// The buffer as samples (int16 or float32).
    pub(crate) fn samples<T: Sample>(&mut self) -> &mut [T] {
        // SAFETY: any bytes are valid samples.
        match unsafe { self.bytes().align_to_mut::<T>() } {
            ([], samples, []) => samples,
            // an allocator aligns to at least 8 bytes
            _ => &mut [],
        }
    }

    /// Hands the memory over to the caller.
    pub(crate) fn take(&mut self) -> *mut c_void {
        std::mem::replace(&mut self.data, null::<c_void>().cast_mut())
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if !self.data.is_null() {
            // SAFETY: allocated in `new` and not handed over.
            unsafe { free(self.data) }
        }
    }
}

/// Types for which any bytes are a value.
pub(crate) trait Sample {}
impl Sample for i16 {}
impl Sample for f32 {}

/// Frees memory of the allocator of HDF5.
///
/// # Safety
/// `data` comes from that allocator and is not used any more.
pub(crate) unsafe fn free(data: *mut c_void) {
    // SAFETY: the caller's. Without its functions, HDF5 is taken to use the
    // allocator of the C library, as it does unless built for debugging.
    unsafe {
        match library() {
            Some(h) => {
                (h.free)(data);
            }
            None => process::free(data),
        }
    }
}

/// Adds a line to the error stack of HDF5.
pub(crate) fn push_error(text: &CStr) {
    let Some(errors) = library().and_then(|h| h.errors) else { return };
    // SAFETY: `H5Epush2` on the default stack (0), with the identifiers of
    // HDF5's own classes, and a format for the one argument that follows.
    unsafe {
        (errors.push)(
            0,
            c"invicodecs-hdf5".as_ptr(),
            c"filter".as_ptr(),
            0,
            *errors.class,
            *errors.major,
            *errors.minor,
            c"%s".as_ptr(),
            text.as_ptr(),
        );
    }
}

/// The modules loaded in this process.
mod process {
    use super::*;

    /// Address of a symbol in one module, or null.
    type Finder<'a> = &'a dyn Fn(&CStr) -> *const c_void;
    /// Told of each module in turn, until it returns true.
    type Visitor<'a> = &'a mut dyn FnMut(Finder) -> bool;

    unsafe extern "C" {
        pub(super) fn calloc(n: usize, size: usize) -> *mut c_void;
        pub(super) fn free(data: *mut c_void);
    }

    #[cfg(unix)]
    mod system {
        use super::*;

        unsafe extern "C" {
            fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
            fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
            fn dlclose(handle: *mut c_void) -> c_int;
        }

        const RTLD_LAZY: c_int = 1;
        #[cfg(target_vendor = "apple")]
        const RTLD_NOLOAD: c_int = 0x10;
        #[cfg(not(target_vendor = "apple"))]
        const RTLD_NOLOAD: c_int = 4;
        #[cfg(target_vendor = "apple")]
        const RTLD_DEFAULT: *mut c_void = -2isize as *mut c_void;
        #[cfg(not(target_vendor = "apple"))]
        const RTLD_DEFAULT: *mut c_void = null::<c_void>().cast_mut();

        pub(super) fn modules(use_module: Visitor) {
            // SAFETY: names end with a zero byte.
            if use_module(&|name| unsafe { dlsym(RTLD_DEFAULT, name.as_ptr()) }) {
                return;
            }
            // Python loads its extensions, and the HDF5 they bring, without
            // sharing their symbols: they are found module by module.
            for path in paths() {
                // SAFETY: gives a handle on a module already loaded, or null.
                let handle = unsafe { dlopen(path.as_ptr(), RTLD_LAZY | RTLD_NOLOAD) };
                if handle.is_null() {
                    continue;
                }
                // SAFETY: a valid handle.
                let done = use_module(&|name| unsafe { dlsym(handle, name.as_ptr()) });
                // SAFETY: closed once. The module stays loaded: this process
                // had it before.
                unsafe { dlclose(handle) };
                if done {
                    return;
                }
            }
        }

        #[cfg(target_vendor = "apple")]
        fn paths() -> Vec<std::ffi::CString> {
            unsafe extern "C" {
                fn _dyld_image_count() -> u32;
                fn _dyld_get_image_name(index: u32) -> *const c_char;
            }
            // SAFETY: a name is null or a string.
            unsafe {
                let names = (0.._dyld_image_count()).map(|i| _dyld_get_image_name(i));
                names.filter(|p| !p.is_null()).map(|p| CStr::from_ptr(p).to_owned()).collect()
            }
        }

        #[cfg(not(target_vendor = "apple"))]
        fn paths() -> Vec<std::ffi::CString> {
            /// Start of `struct dl_phdr_info`.
            #[repr(C)]
            struct Info {
                address: usize,
                name: *const c_char,
            }
            unsafe extern "C" {
                fn dl_iterate_phdr(
                    callback: unsafe extern "C" fn(*const Info, usize, *mut c_void) -> c_int,
                    data: *mut c_void,
                ) -> c_int;
            }
            unsafe extern "C" fn collect(info: *const Info, _: usize, data: *mut c_void) -> c_int {
                // SAFETY: `data` is the vector below, and a name is null or a
                // string that lives during the call.
                unsafe {
                    if !(*info).name.is_null() {
                        let name = CStr::from_ptr((*info).name).to_owned();
                        if !name.is_empty() {
                            (*data.cast::<Vec<std::ffi::CString>>()).push(name);
                        }
                    }
                }
                0
            }
            let mut names = Vec::new();
            // SAFETY: `collect` only writes to `names`.
            unsafe { dl_iterate_phdr(collect, (&raw mut names).cast()) };
            names
        }
    }

    #[cfg(windows)]
    mod system {
        use super::*;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut c_void;
            fn K32EnumProcessModules(
                process: *mut c_void,
                modules: *mut *mut c_void,
                bytes: u32,
                needed: *mut u32,
            ) -> c_int;
            fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
        }

        pub(super) fn modules(use_module: Visitor) {
            let mut list = vec![null::<c_void>().cast_mut(); 4096];
            let mut needed = 0;
            // SAFETY: the size of `list` in bytes.
            let found = unsafe {
                K32EnumProcessModules(
                    GetCurrentProcess(),
                    list.as_mut_ptr(),
                    size_of_val(&list[..]) as u32,
                    &mut needed,
                )
            };
            if found == 0 {
                return;
            }
            list.truncate(needed as usize / size_of::<*mut c_void>());
            for module in list {
                // SAFETY: a module of this process, and names that end with a
                // zero byte.
                if use_module(&|name| unsafe { GetProcAddress(module, name.as_ptr()) }) {
                    return;
                }
            }
        }
    }

    /// The first HDF5 of the process for which `choose` returns something.
    pub(super) fn libraries<R>(choose: &mut dyn FnMut(Hdf5) -> Option<R>) -> Option<R> {
        let mut chosen = None;
        system::modules(&mut |find| {
            chosen = Hdf5::from(find).and_then(&mut *choose);
            chosen.is_some()
        });
        chosen
    }
}
