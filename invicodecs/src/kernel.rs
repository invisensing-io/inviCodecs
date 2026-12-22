//! Choice of the vector kernels at run time.
//!
//! Every hot loop of the codecs is a generic function over [`Isa`], compiled
//! twice: once for the build's own target (the scalar twin) and once inside a
//! function that enables AVX2. Both do the same integer arithmetic and the
//! same IEEE 754 operations in the same order (never a fused multiply-add),
//! so they write the same bytes and rebuild the same samples.

/// Instruction set used by an encoder or a decoder.
///
/// The choice changes the speed only: every kernel produces the same bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// Portable code.
    Scalar,
    /// AVX2 with BMI1, BMI2 and LZCNT (x86-64 only).
    Avx2,
}

impl Kernel {
    /// The fastest kernel this CPU runs.
    pub fn detected() -> Kernel {
        if avx2_available() { Kernel::Avx2 } else { Kernel::Scalar }
    }

    /// Every kernel this CPU runs, [`Kernel::Scalar`] first.
    pub fn available() -> &'static [Kernel] {
        if avx2_available() { &[Kernel::Scalar, Kernel::Avx2] } else { &[Kernel::Scalar] }
    }

    /// `self` if this CPU runs it, else [`Kernel::Scalar`]. Encoders and
    /// decoders store only the result of this function: the dispatch macro
    /// relies on it.
    pub(crate) fn usable(self) -> Kernel {
        if self == Kernel::Avx2 && !avx2_available() { Kernel::Scalar } else { self }
    }
}

fn avx2_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("bmi1")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("lzcnt")
            && is_x86_feature_detected!("popcnt")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Instruction set a generic hot loop is compiled for.
pub(crate) trait Isa {
    /// Whether AVX2 intrinsics may be executed.
    const AVX2: bool;
}

pub(crate) struct Portable;

impl Isa for Portable {
    const AVX2: bool = false;
}

#[cfg(target_arch = "x86_64")]
pub(crate) struct WithAvx2;

#[cfg(target_arch = "x86_64")]
impl Isa for WithAvx2 {
    const AVX2: bool = true;
}

/// Declares `fn $name(kernel, args...)`, which runs `$generic::<Isa>(args...)`
/// compiled for `kernel`. `$generic` must be `#[inline(always)]`, so that its
/// body is compiled with the features of the function it is inlined into.
macro_rules! dispatched {
    ($(#[$meta:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? = $generic:ident) => {
        $(#[$meta])*
        #[allow(clippy::too_many_arguments)]
        $vis fn $name(kernel: $crate::kernel::Kernel, $($arg: $ty),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
                #[allow(clippy::too_many_arguments)]
                fn with_avx2($($arg: $ty),*) $(-> $ret)? {
                    $generic::<$crate::kernel::WithAvx2>($($arg),*)
                }
                if kernel == $crate::kernel::Kernel::Avx2 {
                    // SAFETY: `Kernel::Avx2` reaches this point only through
                    // `Kernel::usable`, which checked the CPU.
                    return unsafe { with_avx2($($arg),*) };
                }
            }
            let _ = kernel;
            $generic::<$crate::kernel::Portable>($($arg),*)
        }
    };
}
pub(crate) use dispatched;

/// Transposes an 8 x 8 matrix of 32-bit values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) fn transpose8(r: [core::arch::x86_64::__m256i; 8]) -> [core::arch::x86_64::__m256i; 8] {
    use core::arch::x86_64::*;
    let (a0, a1) = (_mm256_unpacklo_epi32(r[0], r[1]), _mm256_unpackhi_epi32(r[0], r[1]));
    let (a2, a3) = (_mm256_unpacklo_epi32(r[2], r[3]), _mm256_unpackhi_epi32(r[2], r[3]));
    let (a4, a5) = (_mm256_unpacklo_epi32(r[4], r[5]), _mm256_unpackhi_epi32(r[4], r[5]));
    let (a6, a7) = (_mm256_unpacklo_epi32(r[6], r[7]), _mm256_unpackhi_epi32(r[6], r[7]));
    let (b0, b1) = (_mm256_unpacklo_epi64(a0, a2), _mm256_unpackhi_epi64(a0, a2));
    let (b2, b3) = (_mm256_unpacklo_epi64(a1, a3), _mm256_unpackhi_epi64(a1, a3));
    let (b4, b5) = (_mm256_unpacklo_epi64(a4, a6), _mm256_unpackhi_epi64(a4, a6));
    let (b6, b7) = (_mm256_unpacklo_epi64(a5, a7), _mm256_unpackhi_epi64(a5, a7));
    [
        _mm256_permute2x128_si256(b0, b4, 0x20),
        _mm256_permute2x128_si256(b1, b5, 0x20),
        _mm256_permute2x128_si256(b2, b6, 0x20),
        _mm256_permute2x128_si256(b3, b7, 0x20),
        _mm256_permute2x128_si256(b0, b4, 0x31),
        _mm256_permute2x128_si256(b1, b5, 0x31),
        _mm256_permute2x128_si256(b2, b6, 0x31),
        _mm256_permute2x128_si256(b3, b7, 0x31),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_detected_kernel_is_available_and_usable() {
        assert!(Kernel::available().contains(&Kernel::detected()));
        assert_eq!(Kernel::available()[0], Kernel::Scalar);
        for &k in Kernel::available() {
            assert_eq!(k.usable(), k);
        }
    }
}
