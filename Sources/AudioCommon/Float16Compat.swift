#if canImport(CoreML)
import Accelerate
import CoreML

// Float16 access that compiles on all macOS architectures.
//
// The native `Float16` type is unavailable on macOS x86_64, so this file
// provides: a scalar bit-level half→float converter for strided element
// reads, and vImage-based bulk MLMultiArray helpers (SIMD-accelerated on
// both architectures, operating on the raw 16-bit storage).

/// Convert one IEEE-754 half-precision value (as raw bits) to Float.
/// Handles normals, subnormals, ±0, ±inf, and NaN.
@inline(__always)
public func float16BitsToFloat(_ h: UInt16) -> Float {
    let sign = UInt32(h & 0x8000) << 16
    let exp = UInt32(h & 0x7C00) >> 10
    let mant = UInt32(h & 0x03FF)
    let bits: UInt32
    if exp == 0 {
        if mant == 0 {
            bits = sign
        } else {
            // Subnormal half: renormalize into a float exponent.
            var m = mant
            var e: UInt32 = 113  // 127 - 15 + 1
            while m & 0x0400 == 0 {
                m <<= 1
                e -= 1
            }
            bits = sign | (e << 23) | ((m & 0x03FF) << 13)
        }
    } else if exp == 0x1F {
        bits = sign | 0x7F80_0000 | (mant << 13)
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13)
    }
    return Float(bitPattern: bits)
}

extension MLMultiArray {

    /// Copy `values` into this `.float16` array starting at element 0 and
    /// zero-fill any remaining elements.
    public func fillFloat16(_ values: [Float]) {
        precondition(dataType == .float16)
        let total = count
        let n = min(values.count, total)
        if n > 0 {
            values.withUnsafeBufferPointer { src in
                var srcBuf = vImage_Buffer(
                    data: UnsafeMutableRawPointer(mutating: src.baseAddress),
                    height: 1, width: vImagePixelCount(n), rowBytes: n * 4)
                var dstBuf = vImage_Buffer(
                    data: dataPointer,
                    height: 1, width: vImagePixelCount(n), rowBytes: n * 2)
                vImageConvert_PlanarFtoPlanar16F(&srcBuf, &dstBuf, 0)
            }
        }
        if n < total {
            // 0x0000 is +0.0 in IEEE half precision
            memset(dataPointer.advanced(by: n * 2), 0, (total - n) * 2)
        }
    }

    /// Zero-fill a `.float16` array.
    public func zeroFloat16() {
        precondition(dataType == .float16)
        memset(dataPointer, 0, count * 2)
    }

    /// Read the first `count` elements of a `.float16` array as `[Float]`.
    public func float16Values(count n: Int) -> [Float] {
        precondition(dataType == .float16)
        var out = [Float](repeating: 0, count: n)
        guard n > 0 else { return out }
        out.withUnsafeMutableBufferPointer { dst in
            var srcBuf = vImage_Buffer(
                data: dataPointer,
                height: 1, width: vImagePixelCount(n), rowBytes: n * 2)
            var dstBuf = vImage_Buffer(
                data: dst.baseAddress!,
                height: 1, width: vImagePixelCount(n), rowBytes: n * 4)
            vImageConvert_Planar16FtoPlanarF(&srcBuf, &dstBuf, 0)
        }
        return out
    }
}
#endif
