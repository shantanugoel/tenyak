//! Alignment, hashing and the binary header codec for the disk spill tier.

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::forward::Engine;
use crate::prefix::CachePoint;

use crate::prefixstore::{AuxId, AuxRows};

use super::{DiskAuxBank, DiskEntry, DiskPoint, DiskRange, HeaderErr, HeaderIdent, WriterIdentity, CHECKSUM_CHUNK, CHECKSUM_FIELD_OFF, DIRECT_ALIGN, FIXED_HEADER_LEN, FORMAT_VERSION, MAGIC, MAX_AUX_BANKS};

// ------------------------------------------------------------------ alignment & hashing

#[inline]
pub const fn align_up(n: usize, align: usize) -> usize {
    (n + align - 1) & !(align - 1)
}

#[inline]
pub const fn align_up_u64(n: u64, align: u64) -> u64 {
    (n + align - 1) & !(align - 1)
}

const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

/// Fast 4-lane word-striped FNV-1a (processes 32 bytes/iter as 4 independent
/// u64 FNV-1a lanes, then folds the lanes and any trailing bytes). Saturates
/// host memory bandwidth instead of stalling on a 1-byte serial mul chain,
/// while remaining sensitive to every single-bit flip at every byte offset.
#[inline]
fn fnv1a_bytes(data: &[u8]) -> u64 {
    let mut h0 = FNV_OFFSET ^ 0x9e3779b97f4a7c15;
    let mut h1 = FNV_OFFSET ^ 0xbf58476d1ce4e5b9;
    let mut h2 = FNV_OFFSET ^ 0x94d049bb133111eb;
    let mut h3 = FNV_OFFSET;

    let (chunks, rem) = data.as_chunks::<32>();
    for c in chunks {
        let w0 = u64::from_le_bytes(c[0..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(c[8..16].try_into().unwrap());
        let w2 = u64::from_le_bytes(c[16..24].try_into().unwrap());
        let w3 = u64::from_le_bytes(c[24..32].try_into().unwrap());
        h0 = (h0 ^ w0).wrapping_mul(FNV_PRIME);
        h1 = (h1 ^ w1).wrapping_mul(FNV_PRIME);
        h2 = (h2 ^ w2).wrapping_mul(FNV_PRIME);
        h3 = (h3 ^ w3).wrapping_mul(FNV_PRIME);
    }
    let mut h = FNV_OFFSET;
    for lane in [h0, h1, h2, h3] {
        h = (h ^ lane).wrapping_mul(FNV_PRIME);
    }
    for &b in rem {
        h = (h ^ b as u64).wrapping_mul(FNV_PRIME);
    }
    h = (h ^ data.len() as u64).wrapping_mul(FNV_PRIME);
    h
}

/// Compute chunk checksums (FNV-1a per `CHECKSUM_CHUNK`) over a padded buffer.
pub(super) fn hash_chunks(buf: &[u8]) -> Vec<u64> {
    if buf.is_empty() {
        return Vec::new();
    }
    buf.chunks(CHECKSUM_CHUNK).map(fnv1a_bytes).collect()
}
pub(super) fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Compute a 256-bit fingerprint identifying the exact model checkpoint,
/// weight format, KV dtype/layout, and active drafter state: the model digest
/// `M` every entry's identity is built on.
pub(crate) fn model_digest(engine: &Engine) -> [u8; 32] {
    engine.prefix_fingerprint()
}

// ------------------------------------------------------------------ binary header codec

fn kind_to_u8(k: CachePoint) -> u8 {
    match k {
        CachePoint::LiveEnd => 0,
        CachePoint::PromptEnd => 1,
        CachePoint::PromptTail => 2,
        CachePoint::Message => 3,
        CachePoint::Reply => 4,
    }
}

fn kind_from_u8(v: u8) -> Result<CachePoint, String> {
    match v {
        0 => Ok(CachePoint::LiveEnd),
        1 => Ok(CachePoint::PromptEnd),
        2 => Ok(CachePoint::PromptTail),
        3 => Ok(CachePoint::Message),
        4 => Ok(CachePoint::Reply),
        other => Err(format!("prefix disk: invalid CachePoint tag {other}")),
    }
}

pub(super) struct HeaderLayout {
    pub(super) header_region_bytes: u64,
    pub(super) ranges: Vec<DiskRange>,
    pub(super) points: Vec<DiskPoint>,
    pub(super) total_file_bytes: u64,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_layout(
    tokens_len: usize,
    calls_len: usize,
    n_aux: usize,
    sizes: &[usize],
    snap_bytes: usize,
    points_meta: &[(usize, CachePoint, Vec<usize>, Option<u32>, &[u8], u64)],
) -> HeaderLayout {
    // Compute exact header byte size up front so payload offsets are fixed before writing.
    let mut hdr_len = FIXED_HEADER_LEN;
    hdr_len += tokens_len * 4;
    hdr_len += calls_len * 8;
    // id(4) + rows_kind(4) + rows(8)
    hdr_len += 16 * n_aux;
    let mut range_nchunks = Vec::with_capacity(sizes.len());
    for &sz in sizes {
        let padded = align_up(sz, DIRECT_ALIGN);
        let nchunks = padded.div_ceil(CHECKSUM_CHUNK);
        range_nchunks.push(nchunks);
        // file_offset(8) + exact_len(8) + padded_len(8) + n_chunks(4) + n_chunks * 8
        hdr_len += 28 + nchunks * 8;
    }
    let state_padded = align_up(snap_bytes, DIRECT_ALIGN);
    let state_nchunks = state_padded.div_ceil(CHECKSUM_CHUNK);
    for p in points_meta {
        // pos(8)+kind(1)+pad(3)+head_next(4)+aux_rows(8 n_aux)+stamp(8)+meta_len(4)
        // +meta_bytes+state_offset(8)+state_len(8)+state_padded(8)+n_chunks(4)
        // +state_nchunks*8
        debug_assert_eq!(p.2.len(), n_aux);
        hdr_len += 56 + 8 * n_aux + p.4.len() + state_nchunks * 8;
    }

    let header_region_bytes = align_up_u64(hdr_len as u64, DIRECT_ALIGN as u64);
    let mut cur = header_region_bytes;
    let mut ranges = Vec::with_capacity(sizes.len());
    for (&sz, &nc) in sizes.iter().zip(&range_nchunks) {
        let padded = align_up_u64(sz as u64, DIRECT_ALIGN as u64);
        ranges.push(DiskRange {
            file_offset: cur,
            exact_len: sz as u64,
            padded_len: padded,
            chunk_checksums: vec![0u64; nc],
        });
        cur += padded;
    }
    let mut points = Vec::with_capacity(points_meta.len());
    for (pos, kind, aux_rows, head_next, point_meta, stamp) in points_meta {
        let (pos, kind, head_next, stamp) = (*pos, *kind, *head_next, *stamp);
        points.push(DiskPoint {
            pos,
            kind,
            aux_rows: aux_rows.clone(),
            head_next,
            point_meta: point_meta.to_vec(),
            stamp,
            state_offset: cur,
            state_len: snap_bytes as u64,
            state_padded: state_padded as u64,
            chunk_checksums: vec![0u64; state_nchunks],
        });
        cur += state_padded as u64;
    }

    HeaderLayout {
        header_region_bytes,
        ranges,
        points,
        total_file_bytes: cur,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_header(
    ident: &WriterIdentity,
    lt_count: u64,
    lt_chain: &[u8; 32],
    uid: u64,
    created_unix: u64,
    aux_banks: &[DiskAuxBank],
    snap_bytes: usize,
    total_file_bytes: u64,
    header_region_bytes: u64,
    tokens: &[u32],
    calls: &[usize],
    ranges: &[DiskRange],
    points: &[DiskPoint],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(header_region_bytes as usize);
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // header_bytes patched below
    out.extend_from_slice(&header_region_bytes.to_le_bytes());
    out.extend_from_slice(&ident.fingerprint);
    out.extend_from_slice(&ident.model_fp);
    out.extend_from_slice(&ident.trust_fp);
    out.extend_from_slice(&lt_count.to_le_bytes());
    out.extend_from_slice(lt_chain);
    out.extend_from_slice(&uid.to_le_bytes());
    out.extend_from_slice(&created_unix.to_le_bytes());
    out.extend_from_slice(&(aux_banks.len() as u64).to_le_bytes());
    out.extend_from_slice(&(snap_bytes as u64).to_le_bytes());
    out.extend_from_slice(&total_file_bytes.to_le_bytes());
    out.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
    out.extend_from_slice(&(calls.len() as u32).to_le_bytes());
    out.extend_from_slice(&(ranges.len() as u32).to_le_bytes());
    out.extend_from_slice(&(points.len() as u32).to_le_bytes());
    debug_assert_eq!(out.len(), CHECKSUM_FIELD_OFF);
    out.extend_from_slice(&0u64.to_le_bytes()); // header_checksum patched below
    debug_assert_eq!(out.len(), FIXED_HEADER_LEN);

    for &t in tokens {
        out.extend_from_slice(&t.to_le_bytes());
    }
    for &c in calls {
        out.extend_from_slice(&(c as u64).to_le_bytes());
    }
    for b in aux_banks {
        out.extend_from_slice(&(b.id as u32).to_le_bytes());
        out.extend_from_slice(&(b.kind as u32).to_le_bytes());
        out.extend_from_slice(&(b.rows as u64).to_le_bytes());
    }
    for r in ranges {
        out.extend_from_slice(&r.file_offset.to_le_bytes());
        out.extend_from_slice(&r.exact_len.to_le_bytes());
        out.extend_from_slice(&r.padded_len.to_le_bytes());
        out.extend_from_slice(&(r.chunk_checksums.len() as u32).to_le_bytes());
        for &ck in &r.chunk_checksums {
            out.extend_from_slice(&ck.to_le_bytes());
        }
    }
    for p in points {
        out.extend_from_slice(&(p.pos as u64).to_le_bytes());
        out.push(kind_to_u8(p.kind));
        out.extend_from_slice(&[0u8; 3]);
        out.extend_from_slice(&p.head_next.unwrap_or(u32::MAX).to_le_bytes());
        for &n in &p.aux_rows {
            out.extend_from_slice(&(n as u64).to_le_bytes());
        }
        out.extend_from_slice(&p.stamp.to_le_bytes());
        out.extend_from_slice(&(p.point_meta.len() as u32).to_le_bytes());
        out.extend_from_slice(&p.point_meta);
        out.extend_from_slice(&p.state_offset.to_le_bytes());
        out.extend_from_slice(&p.state_len.to_le_bytes());
        out.extend_from_slice(&p.state_padded.to_le_bytes());
        out.extend_from_slice(&(p.chunk_checksums.len() as u32).to_le_bytes());
        for &ck in &p.chunk_checksums {
            out.extend_from_slice(&ck.to_le_bytes());
        }
    }

    let hdr_bytes = out.len() as u32;
    out[12..16].copy_from_slice(&hdr_bytes.to_le_bytes());
    let csum = header_checksum(&out);
    out[CHECKSUM_FIELD_OFF..CHECKSUM_FIELD_OFF + 8].copy_from_slice(&csum.to_le_bytes());
    debug_assert_eq!(align_up(out.len(), DIRECT_ALIGN), header_region_bytes as usize);
    out.resize(header_region_bytes as usize, 0);
    out
}

pub(super) fn header_checksum(hdr: &[u8]) -> u64 {
    let mut copy = hdr.to_vec();
    copy[CHECKSUM_FIELD_OFF..CHECKSUM_FIELD_OFF + 8].fill(0);
    fnv1a_bytes(&copy)
}

pub(super) struct DecodedHeader {
    pub(super) ident: HeaderIdent,
    pub(super) entry: DiskEntry,
}

fn read_u32(buf: &[u8], off: &mut usize) -> Result<u32, String> {
    if *off + 4 > buf.len() {
        return Err("prefix disk: truncated header (u32)".into());
    }
    let v = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap());
    *off += 4;
    Ok(v)
}

fn read_u64(buf: &[u8], off: &mut usize) -> Result<u64, String> {
    if *off + 8 > buf.len() {
        return Err("prefix disk: truncated header (u64)".into());
    }
    let v = u64::from_le_bytes(buf[*off..*off + 8].try_into().unwrap());
    *off += 8;
    Ok(v)
}

pub(super) fn decode_header(buf: &[u8], path: PathBuf, actual_file_len: u64) -> Result<DecodedHeader, HeaderErr> {
    // The version comes first, before any length field: a layout that moved
    // `header_region_bytes` must be recognised as newer, never as corrupt.
    if buf.len() < 12 {
        return Err(HeaderErr::Corrupt("prefix disk: header buffer too small".into()));
    }
    if buf[0..8] != MAGIC {
        return Err(HeaderErr::Corrupt("prefix disk: bad magic (torn or foreign file)".into()));
    }
    let ver = u32::from_le_bytes(buf[8..12].try_into().unwrap());
    if ver == 0 {
        return Err(HeaderErr::Corrupt("prefix disk: format version 0".into()));
    }
    if ver < FORMAT_VERSION {
        return Err(HeaderErr::Older { ver, file_bytes: actual_file_len });
    }
    if ver > FORMAT_VERSION {
        return Err(HeaderErr::Newer(ver));
    }
    decode_v4(buf, path, actual_file_len).map_err(HeaderErr::Corrupt)
}

fn decode_v4(buf: &[u8], path: PathBuf, actual_file_len: u64) -> Result<DecodedHeader, String> {
    if buf.len() < FIXED_HEADER_LEN {
        return Err("prefix disk: header buffer too small".into());
    }
    let mut off = 12;
    let header_bytes = read_u32(buf, &mut off)? as usize;
    let header_region_bytes = read_u64(buf, &mut off)?;
    if header_bytes < FIXED_HEADER_LEN
        || header_bytes > buf.len()
        || align_up_u64(header_bytes as u64, DIRECT_ALIGN as u64) != header_region_bytes
    {
        return Err(format!(
            "prefix disk: invalid header length {header_bytes} (region {header_region_bytes})"
        ));
    }
    let mut ident = HeaderIdent {
        model_fp: [0u8; 32],
        fingerprint: [0u8; 32],
        trust_fp: [0u8; 32],
        lt_count: 0,
        lt_chain: [0u8; 32],
    };
    ident.fingerprint.copy_from_slice(&buf[off..off + 32]);
    off += 32;
    ident.model_fp.copy_from_slice(&buf[off..off + 32]);
    off += 32;
    ident.trust_fp.copy_from_slice(&buf[off..off + 32]);
    off += 32;
    ident.lt_count = read_u64(buf, &mut off)?;
    ident.lt_chain.copy_from_slice(&buf[off..off + 32]);
    off += 32;
    let uid = read_u64(buf, &mut off)?;
    let created_unix = read_u64(buf, &mut off)?;
    let n_aux = read_u64(buf, &mut off)?;
    let snap_bytes = read_u64(buf, &mut off)? as usize;
    let total_file_bytes = read_u64(buf, &mut off)?;
    let n_tokens = read_u32(buf, &mut off)? as usize;
    let n_calls = read_u32(buf, &mut off)? as usize;
    let n_ranges = read_u32(buf, &mut off)? as usize;
    let n_points = read_u32(buf, &mut off)? as usize;
    let stored_csum = read_u64(buf, &mut off)?;
    debug_assert_eq!(off, FIXED_HEADER_LEN);

    // Verify header checksum with checksum field zeroed.
    let h = header_checksum(&buf[..header_bytes]);
    if h != stored_csum {
        return Err(format!("prefix disk: header checksum mismatch (got {h:#x}, expected {stored_csum:#x})"));
    }
    if actual_file_len != total_file_bytes {
        return Err(format!(
            "prefix disk: file size {actual_file_len} != header total_file_bytes {total_file_bytes}"
        ));
    }

    if n_aux > MAX_AUX_BANKS as u64 {
        return Err(format!("prefix disk: {n_aux} aux banks (at most {MAX_AUX_BANKS})"));
    }

    let hdr = &buf[..header_bytes];
    let mut tokens = Vec::with_capacity(n_tokens);
    for _ in 0..n_tokens {
        tokens.push(read_u32(hdr, &mut off)?);
    }
    let mut calls = Vec::with_capacity(n_calls);
    for _ in 0..n_calls {
        calls.push(read_u64(hdr, &mut off)? as usize);
    }
    let mut aux_banks: Vec<DiskAuxBank> = Vec::with_capacity(n_aux as usize);
    for _ in 0..n_aux {
        let raw_id = read_u32(hdr, &mut off)?;
        let raw_kind = read_u32(hdr, &mut off)?;
        let rows = read_u64(hdr, &mut off)? as usize;
        let id = AuxId::from_u32(raw_id).ok_or_else(|| format!("prefix disk: unknown aux bank {raw_id}"))?;
        let kind = AuxRows::from_u32(raw_kind)
            .ok_or_else(|| format!("prefix disk: unknown aux rows rule {raw_kind}"))?;
        if aux_banks.iter().any(|b| b.id == id) {
            return Err(format!("prefix disk: aux bank {raw_id} twice"));
        }
        if rows > tokens.len() {
            return Err(format!("prefix disk: aux bank {raw_id} of {rows} rows for {} tokens", tokens.len()));
        }
        if kind == AuxRows::Trunk && rows != tokens.len() {
            return Err(format!("prefix disk: trunk aux bank {raw_id} of {rows} rows for {} tokens", tokens.len()));
        }
        aux_banks.push(DiskAuxBank { id, kind, rows });
    }
    let mut ranges = Vec::with_capacity(n_ranges);
    for _ in 0..n_ranges {
        let file_offset = read_u64(hdr, &mut off)?;
        let exact_len = read_u64(hdr, &mut off)?;
        let padded_len = read_u64(hdr, &mut off)?;
        let nc = read_u32(hdr, &mut off)? as usize;
        if !(file_offset as usize).is_multiple_of(DIRECT_ALIGN)
            || !(padded_len as usize).is_multiple_of(DIRECT_ALIGN)
            || padded_len != align_up_u64(exact_len, DIRECT_ALIGN as u64)
            || file_offset < header_region_bytes
            || file_offset.checked_add(padded_len).is_none_or(|e| e > total_file_bytes)
            || nc != (padded_len as usize).div_ceil(CHECKSUM_CHUNK)
        {
            return Err("prefix disk: malformed range extent in header".into());
        }
        let mut cks = Vec::with_capacity(nc);
        for _ in 0..nc {
            cks.push(read_u64(hdr, &mut off)?);
        }
        ranges.push(DiskRange { file_offset, exact_len, padded_len, chunk_checksums: cks });
    }
    let mut points = Vec::with_capacity(n_points);
    for _ in 0..n_points {
        let pos = read_u64(hdr, &mut off)? as usize;
        if off + 4 > hdr.len() {
            return Err("prefix disk: truncated point tag".into());
        }
        let kind = kind_from_u8(hdr[off])?;
        off += 4;
        let hn_raw = read_u32(hdr, &mut off)?;
        let head_next = if hn_raw == u32::MAX { None } else { Some(hn_raw) };
        let mut aux_rows = Vec::with_capacity(aux_banks.len());
        for _ in 0..aux_banks.len() {
            aux_rows.push(read_u64(hdr, &mut off)? as usize);
        }
        let stamp = read_u64(hdr, &mut off)?;
        let meta_len = read_u32(hdr, &mut off)? as usize;
        if off + meta_len > hdr.len() {
            return Err("prefix disk: truncated point metadata".into());
        }
        let point_meta = hdr[off..off + meta_len].to_vec();
        off += meta_len;
        let state_offset = read_u64(hdr, &mut off)?;
        let state_len = read_u64(hdr, &mut off)?;
        let state_padded = read_u64(hdr, &mut off)?;
        let nc = read_u32(hdr, &mut off)? as usize;
        if !(state_offset as usize).is_multiple_of(DIRECT_ALIGN)
            || !(state_padded as usize).is_multiple_of(DIRECT_ALIGN)
            || state_len != snap_bytes as u64
            || state_padded != align_up_u64(state_len, DIRECT_ALIGN as u64)
            || state_offset < header_region_bytes
            || state_offset.checked_add(state_padded).is_none_or(|e| e > total_file_bytes)
            || nc != (state_padded as usize).div_ceil(CHECKSUM_CHUNK)
            || pos > tokens.len()
            || aux_banks.iter().zip(&aux_rows).any(|(b, &n)| match b.kind {
                AuxRows::Trunk => n != pos,
                AuxRows::Own => n.min(pos) > b.rows,
            })
        {
            return Err("prefix disk: malformed point entry in header".into());
        }
        let mut cks = Vec::with_capacity(nc);
        for _ in 0..nc {
            cks.push(read_u64(hdr, &mut off)?);
        }
        points.push(DiskPoint {
            pos,
            kind,
            aux_rows,
            head_next,
            point_meta,
            stamp,
            state_offset,
            state_len,
            state_padded,
            chunk_checksums: cks,
        });
    }
    if off != header_bytes {
        return Err(format!("prefix disk: trailing header bytes ({off} != {header_bytes})"));
    }
    if points.is_empty() {
        return Err("prefix disk: entry has no resume points".into());
    }
    let stamp = points.iter().map(|p| p.stamp).max().unwrap_or(0);
    Ok(DecodedHeader {
        ident,
        entry: DiskEntry {
            uid,
            path,
            file_bytes: total_file_bytes,
            created_unix,
            stamp,
            tokens,
            calls,
            aux_banks,
            snap_bytes,
            ranges,
            points,
        },
    })
}
