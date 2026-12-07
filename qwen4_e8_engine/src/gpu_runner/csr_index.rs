use crate::loader::ExpertMeta;

/// Store the entry offset at the start of each group of four packed rows.
/// The shader adds up to three preceding counts to recover an individual row.
pub(super) fn append(aux: &mut Vec<u32>, weights: &[u8], exp: &ExpertMeta, rows: usize) -> Result<u32, String> {
    let start = (exp.e8_bytes + exp.micro_scales_bytes + exp.row_scale_bytes) as usize;
    if exp.csr.row_counts_bytes != rows as u64 || start + rows > exp.nbytes as usize {
        return Err(format!("Invalid packed CSR row counts at expert offset {}", exp.offset));
    }
    let base = exp.offset as usize + start;
    let counts = weights.get(base..base + rows)
        .ok_or_else(|| format!("Packed CSR row counts outside weights at offset {base}"))?;
    let offset = u32::try_from(aux.len()).map_err(|e| e.to_string())?;
    let nnz = append_groups(aux, counts);
    if nnz != exp.csr.nnz {
        return Err(format!("Packed CSR row counts sum to {nnz}, expected {} at offset {base}", exp.csr.nnz));
    }
    Ok(offset)
}

fn append_groups(aux: &mut Vec<u32>, counts: &[u8]) -> u32 {
    let mut offset = 0u32;
    aux.reserve(counts.len().div_ceil(4));
    for group in counts.chunks(4) {
        aux.push(offset);
        offset += group.iter().map(|&n| u32::from(n)).sum::<u32>();
    }
    offset
}

#[cfg(test)]
mod tests {
    use super::append_groups;

    #[test]
    fn four_row_groups_match_a_full_prefix_including_the_last_partial_group() {
        let counts = [2, 0, 255, 1, 0, 3, 4, 5, 6, 7];
        let mut aux = vec![123];
        assert_eq!(append_groups(&mut aux, &counts), 283);
        for row in 0..counts.len() {
            let sum = |slice: &[u8]| slice.iter().copied().map(u32::from).sum::<u32>();
            assert_eq!(aux[1 + row / 4] + sum(&counts[row & !3..row]), sum(&counts[..row]));
        }
    }
}
