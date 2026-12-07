/// Four base-5 digits packed into four 3-bit fields. E8_MED decodes an
/// 18-bit code with two lookups, at indices code % 625 and code / 625.
pub(super) fn digit_table() -> impl Iterator<Item = u32> {
    (0u32..625).map(|mut code| {
        let mut packed = 0;
        for shift in [0, 3, 6, 9] {
            packed |= (code % 5) << shift;
            code /= 5;
        }
        packed
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn lookup_matches_serial_decode_for_every_18_bit_code() {
        let table: Vec<_> = super::digit_table().collect();
        for code in 0u32..(1 << 18) {
            // Same bounded multiply and correction as gpu_e8.wgsl.
            let approx = (code * 13421) >> 23;
            let rem = code - approx * 625;
            let adjust = u32::from(rem >= 625);
            let hi = approx + adjust;
            let lo = rem - adjust * 625;
            let packed = table[lo as usize] | (table[hi as usize] << 12);
            let mut source = code;
            for shift in (0..21).step_by(3) {
                assert_eq!((packed >> shift) & 7, source % 5);
                source /= 5;
            }
            assert_eq!(packed >> 21, source);
        }
    }
}
