//! CPU-only unit tests for the disk spill tier.

use std::fs;
use std::path::PathBuf;

use crate::fingerprint::LtChain;
use crate::prefix::CachePoint;
use crate::prefixstore::{AuxId, AuxRows};

use super::format::{compute_layout, decode_header, encode_header, header_checksum, HeaderLayout};
use super::index::{remove_from, scan_dir_with, Removal};
use super::io::check_direct_alignment;
use super::{
    banks_match, flock, open_dir_lock, point_bank_rows, verdict, DiskAuxBank, DiskEntry, DiskStats, HeaderErr,
    HeaderIdent, StoreIdentity, Verdict, WriterIdentity, CHECKSUM_FIELD_OFF, LOCK_FILE, MAGIC,
};

fn writer_ident() -> WriterIdentity {
    WriterIdentity { fingerprint: [0xABu8; 32], model_fp: [0xCDu8; 32], trust_fp: [0xEFu8; 32] }
}

const MTP_OWN_5: DiskAuxBank = DiskAuxBank { id: AuxId::MtpKv, kind: AuxRows::Own, rows: 5 };
const DSPARK_TRUNK_5: DiskAuxBank = DiskAuxBank { id: AuxId::DsparkKv, kind: AuxRows::Trunk, rows: 5 };

fn encoded_header() -> (Vec<u8>, HeaderLayout) {
    encoded_with(&[MTP_OWN_5], &[(5, 5)])
}

/// A five-token header with `banks` and one point per `(pos, own rows)`.
fn encoded_with(banks: &[DiskAuxBank], points: &[(usize, usize)]) -> (Vec<u8>, HeaderLayout) {
    let rows: Vec<(usize, Vec<usize>)> =
        points.iter().map(|&(pos, own)| (pos, point_bank_rows(banks, pos, own))).collect();
    encoded_raw(banks, &rows)
}

/// [`encoded_with`] with each point's per-bank rows as given.
fn encoded_raw(banks: &[DiskAuxBank], points: &[(usize, Vec<usize>)]) -> (Vec<u8>, HeaderLayout) {
    let tokens = vec![10u32, 20, 30, 40, 50];
    let calls = vec![3, 5];
    let sizes = vec![1024usize, 5000, 0];
    let snap_bytes = 6000usize;
    let meta = crate::runner::encode_u32_slice(&[111, 222]);
    let pts_meta: Vec<_> = points
        .iter()
        .map(|(pos, rows)| (*pos, CachePoint::LiveEnd, rows.clone(), Some(99u32), meta.as_slice(), 42u64))
        .collect();
    let mut layout = compute_layout(tokens.len(), calls.len(), banks.len(), &sizes, snap_bytes, &pts_meta);
    layout.ranges[0].chunk_checksums[0] = 0x1111;
    layout.ranges[1].chunk_checksums[0] = 0x2222;
    layout.points[0].chunk_checksums[0] = 0x3333;
    let encoded = encode_header(
        &writer_ident(),
        3,
        &[0x77u8; 32],
        7,
        1_700_000_000,
        banks,
        snap_bytes,
        layout.total_file_bytes,
        layout.header_region_bytes,
        &tokens,
        &calls,
        &layout.ranges,
        &layout.points,
    );
    (encoded, layout)
}

#[test]
fn header_roundtrip_and_corruption_controls() {
    let (encoded, layout) = encoded_header();
    assert_eq!(encoded.len(), layout.header_region_bytes as usize);
    let dec = decode_header(&encoded, PathBuf::from("entry.tpx"), layout.total_file_bytes).unwrap();
    assert_eq!(dec.ident.fingerprint, [0xABu8; 32]);
    assert_eq!(dec.ident.model_fp, [0xCDu8; 32]);
    assert_eq!(dec.ident.trust_fp, [0xEFu8; 32]);
    assert_eq!(dec.ident.lt_count, 3);
    assert_eq!(dec.ident.lt_chain, [0x77u8; 32]);
    assert_eq!(dec.entry.uid, 7);
    assert_eq!(dec.entry.tokens, vec![10u32, 20, 30, 40, 50]);
    assert_eq!(dec.entry.calls, vec![3, 5]);
    assert_eq!(dec.entry.ranges.iter().map(|r| r.exact_len as usize).collect::<Vec<_>>(), vec![1024, 5000, 0]);
    assert_eq!(dec.entry.points.len(), 1);
    assert_eq!(dec.entry.points[0].head_next, Some(99));
    assert_eq!(crate::runner::decode_u32_slice(&dec.entry.points[0].point_meta), vec![111, 222]);

    // Negative control 1: single-bit flip in header fails checksum.
    let mut flipped = encoded.clone();
    flipped[30] ^= 0x01;
    assert!(matches!(
        decode_header(&flipped, PathBuf::from("entry.tpx"), layout.total_file_bytes),
        Err(HeaderErr::Corrupt(_))
    ));

    // Negative control 2: truncated file size fails check.
    assert!(matches!(
        decode_header(&encoded, PathBuf::from("entry.tpx"), layout.total_file_bytes - 4096),
        Err(HeaderErr::Corrupt(_))
    ));

    // Negative control 3: torn magic (all zeros) fails check.
    let mut torn = encoded.clone();
    torn[0..8].fill(0);
    assert!(matches!(
        decode_header(&torn, PathBuf::from("entry.tpx"), layout.total_file_bytes),
        Err(HeaderErr::Corrupt(_))
    ));
}

/// The version is read before any length field, so a layout that moved
/// `header_region_bytes` is kept as newer, never deleted as corrupt.
#[test]
fn header_version_is_checked_first() {
    let versioned = |ver: u32, len: usize| {
        let mut b = vec![0u8; len];
        b[0..8].copy_from_slice(&MAGIC);
        b[8..12].copy_from_slice(&ver.to_le_bytes());
        b
    };
    let decode = |b: &[u8]| decode_header(b, PathBuf::from("entry.tpx"), b.len() as u64);
    // an older buffer is Older, whatever its length holds past the version
    for (ver, len) in [(3, 120), (2, 120), (1, 120), (3, 12)] {
        match decode(&versioned(ver, len)) {
            Err(HeaderErr::Older { ver: got, file_bytes }) => assert_eq!((got, file_bytes), (ver, len as u64)),
            other => panic!("v{ver}, {len} bytes: expected Older, got {}", match other {
                Ok(_) => "a decoded header".to_string(),
                Err(e) => format!("{e:?}"),
            }),
        }
    }
    // a current header shorter than its fixed part, ver 0, and a buffer without a version
    assert!(matches!(decode(&versioned(4, 100)), Err(HeaderErr::Corrupt(_))));
    assert!(matches!(decode(&versioned(0, 120)), Err(HeaderErr::Corrupt(_))));
    assert!(matches!(decode(&versioned(3, 12)[..11]), Err(HeaderErr::Corrupt(_))));
    // ver 5 is Newer, whatever its header_region_bytes says
    let (encoded, layout) = encoded_header();
    let mut newer = encoded.clone();
    newer[8..12].copy_from_slice(&5u32.to_le_bytes());
    newer[16..24].copy_from_slice(&0xdead_beefu64.to_le_bytes());
    assert!(matches!(
        decode_header(&newer, PathBuf::from("entry.tpx"), layout.total_file_bytes),
        Err(HeaderErr::Newer(5))
    ));
    // a v4 header with a garbage header_region_bytes is still Corrupt
    let mut bogus = encoded.clone();
    bogus[16..24].copy_from_slice(&0xdead_beefu64.to_le_bytes());
    assert!(matches!(
        decode_header(&bogus, PathBuf::from("entry.tpx"), layout.total_file_bytes),
        Err(HeaderErr::Corrupt(_))
    ));
}

#[test]
fn header_v4_roundtrip_aux_banks() {
    for banks in [&[][..], &[MTP_OWN_5][..], &[DSPARK_TRUNK_5][..], &[MTP_OWN_5, DSPARK_TRUNK_5][..]] {
        let (encoded, layout) = encoded_with(banks, &[(5, 4), (2, 4)]);
        let dec = decode_header(&encoded, PathBuf::from("entry.tpx"), layout.total_file_bytes).unwrap();
        assert_eq!(dec.entry.aux_banks, banks);
        assert_eq!(dec.entry.tokens, vec![10u32, 20, 30, 40, 50]);
        assert_eq!(dec.entry.calls, vec![3, 5]);
        assert_eq!(dec.entry.snap_bytes, 6000);
        for (p, (pos, q)) in dec.entry.points.iter().zip([(5, &layout.points[0]), (2, &layout.points[1])]) {
            assert_eq!((p.pos, p.head_next, p.stamp), (pos, Some(99), 42));
            assert_eq!(p.aux_rows, point_bank_rows(banks, pos, 4));
            assert_eq!((p.state_offset, &p.chunk_checksums), (q.state_offset, &q.chunk_checksums));
        }
    }
}

/// The v4 framing, byte for byte: change it on purpose only.
#[test]
fn header_v4_golden() {
    let banks = [DiskAuxBank { id: AuxId::MtpKv, kind: AuxRows::Own, rows: 4 }];
    let (encoded, _) = encoded_with(&banks, &[(5, 4), (3, 3)]);
    let mut h = crate::util::Sha256::new();
    h.update(&encoded);
    let got: String = h.finish().iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(got, "304a2dd76db30863d7be29ebbe391d410d8f00c5a5491c4bccd0cb50496be7ba");
}

#[test]
fn header_v4_rejects_bad_banks() {
    let corrupt = |what: &str, encoded: &[u8], layout: &HeaderLayout, want: &str| {
        match decode_header(encoded, PathBuf::from("entry.tpx"), layout.total_file_bytes) {
            Err(HeaderErr::Corrupt(e)) => assert!(e.contains(want), "{what}: {e}"),
            Err(e) => panic!("{what}: {e:?}"),
            Ok(_) => panic!("{what}: decoded"),
        }
    };
    let bank = |rows| DiskAuxBank { rows, ..MTP_OWN_5 };
    let (e, l) = encoded_with(&[bank(5); 9], &[(5, 5)]);
    corrupt("nine banks", &e, &l, "9 aux banks");
    let (e, l) = encoded_with(&[bank(5), bank(5)], &[(5, 5)]);
    corrupt("a duplicate id", &e, &l, "twice");
    let (e, l) = encoded_with(&[DiskAuxBank { rows: 4, ..DSPARK_TRUNK_5 }], &[(5, 5)]);
    corrupt("a trunk bank short of the tokens", &e, &l, "trunk aux bank");
    let (e, l) = encoded_with(&[bank(6)], &[(5, 5)]);
    corrupt("an own bank above the tokens", &e, &l, "aux bank");
    let (e, l) = encoded_raw(&[bank(4)], &[(5, vec![6])]);
    corrupt("a point's own rows above the entry's", &e, &l, "malformed point");
    let (e, l) = encoded_raw(&[DSPARK_TRUNK_5], &[(5, vec![4])]);
    corrupt("a point's trunk rows short of its position", &e, &l, "malformed point");
    // the id and the rows rule are typed in the writer: patch the bytes
    let (encoded, layout) = encoded_header();
    // fixed header, five tokens, two calls, then the bank's id and rows rule
    let at = super::FIXED_HEADER_LEN + 5 * 4 + 2 * 8;
    for (what, off, value, want) in [("an unknown id", at, 77u32, "unknown aux bank"), ("a bad rows rule", at + 4, 2, "rows rule")] {
        let mut bad = encoded.clone();
        bad[off..off + 4].copy_from_slice(&value.to_le_bytes());
        let len = u32::from_le_bytes(bad[12..16].try_into().unwrap()) as usize;
        let csum = header_checksum(&bad[..len]);
        bad[CHECKSUM_FIELD_OFF..CHECKSUM_FIELD_OFF + 8].copy_from_slice(&csum.to_le_bytes());
        corrupt(what, &bad, &layout, want);
    }
}

#[test]
fn restore_refuses_bank_mismatch() {
    let engine = [DiskAuxBank { rows: 0, ..MTP_OWN_5 }];
    assert!(banks_match(&[MTP_OWN_5], &engine), "rows are the entry's own");
    assert!(banks_match(&[], &[]));
    assert!(!banks_match(&[DSPARK_TRUNK_5], &engine), "another bank");
    assert!(!banks_match(&[DiskAuxBank { kind: AuxRows::Trunk, ..MTP_OWN_5 }], &engine), "another rows rule");
    assert!(!banks_match(&[], &engine), "a missing bank");
    assert!(!banks_match(&[MTP_OWN_5, DSPARK_TRUNK_5], &engine), "an extra bank");
}

#[test]
fn older_layout_is_stale_and_prunable() {
    let dir = std::env::temp_dir().join(format!("tenyak-prefixdisk-older-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("entry-0000000000000009.tpx");
    let mut v3 = vec![0u8; 8192];
    v3[0..8].copy_from_slice(&MAGIC);
    v3[8..12].copy_from_slice(&3u32.to_le_bytes());
    fs::write(&path, &v3).unwrap();
    let read = |p: &std::path::Path| {
        let bytes = fs::read(p).unwrap();
        decode_header(&bytes, p.to_path_buf(), bytes.len() as u64)
    };
    let lt = LtChain::from_picks(&[]);
    let scan = |prune_only| {
        let mut stats = DiskStats::default();
        let (entries, max_uid) = scan_dir_with(&dir, read, &me(), &lt, 0, prune_only, &mut stats).unwrap();
        assert!(entries.is_empty());
        assert_eq!(max_uid, 9, "its uid is not reused");
        stats
    };
    let s = scan(false);
    assert!(path.exists(), "an older layout is never unlinked by a normal open");
    assert_eq!((s.stale, s.stale_bytes, s.fingerprint_mismatches, s.corrupt), (1, 8192, 0, 0));
    let s = scan(true);
    assert!(!path.exists());
    assert_eq!((s.pruned, s.pruned_bytes, s.stale), (1, 8192, 0));
    let _ = fs::remove_dir_all(&dir);
}

fn me() -> StoreIdentity {
    StoreIdentity { model: [0x01u8; 32], full: [0x02u8; 32], trusted: [0x03u8; 32], trust: false }
}

fn header_for(me: &StoreIdentity, lt_count: u64, lt_chain: [u8; 32]) -> HeaderIdent {
    HeaderIdent {
        model_fp: me.model,
        fingerprint: me.full,
        trust_fp: me.trusted,
        lt_count,
        lt_chain,
    }
}

#[test]
fn verdict_ours_foreign_and_stale() {
    let picks = [[8, 16, 32, 64, 3], [8, 16, 64, 64, 1]];
    let lt = LtChain::from_picks(&picks);
    let (count, head) = lt.head();
    let id = me();
    assert_eq!(verdict(&header_for(&id, count, head), &id, &lt), Verdict::Ours);

    // another model
    let mut other = header_for(&id, count, head);
    other.model_fp = [0x99u8; 32];
    assert_eq!(verdict(&other, &id, &lt), Verdict::Foreign);

    // another build (B differs)
    let mut stale = header_for(&id, count, head);
    stale.fingerprint = [0x42u8; 32];
    assert_eq!(verdict(&stale, &id, &lt), Verdict::Stale);

    // another pick table: a diverged pick, and a reader with fewer picks
    let diverged = LtChain::from_picks(&[[8, 16, 32, 64, 3], [8, 16, 64, 64, 2]]);
    let (_, d) = diverged.head();
    assert_eq!(verdict(&header_for(&id, count, d), &id, &lt), Verdict::Stale);
    let shorter = LtChain::from_picks(&picks[..1]);
    assert_eq!(verdict(&header_for(&id, count, head), &id, &shorter), Verdict::Stale);
    // a header written with no picks at all is ours for an empty reader
    let empty = LtChain::from_picks(&[]);
    let (_, seed) = empty.head();
    assert_eq!(verdict(&header_for(&id, 0, seed), &id, &lt), Verdict::Ours);
}

#[test]
fn verdict_trust_and_trust_written_entries() {
    let picks = [[8, 16, 32, 64, 3]];
    let lt = LtChain::from_picks(&picks);
    let (count, head) = lt.head();
    let normal = me();
    let trust = StoreIdentity { trust: true, ..normal };

    // a trust reader compares trust_fp: another kernel is accepted
    let mut other_kernel = header_for(&normal, count, head);
    other_kernel.fingerprint = [0x42u8; 32];
    assert_eq!(verdict(&other_kernel, &trust, &lt), Verdict::Ours);
    // ... but another knob (a different trust_fp) is not
    let mut other_knob = header_for(&normal, count, head);
    other_knob.trust_fp = [0x43u8; 32];
    assert_eq!(verdict(&other_knob, &trust, &lt), Verdict::Stale);
    // ... and neither is another model
    let mut other_model = header_for(&normal, count, head);
    other_model.model_fp = [0x99u8; 32];
    assert_eq!(verdict(&other_model, &trust, &lt), Verdict::Foreign);

    // a trust-written entry carries the trust digest in `fingerprint`: a
    // normal process of the same build must treat it as stale, and another
    // trust process as its own
    let written = HeaderIdent {
        model_fp: normal.model,
        fingerprint: normal.trusted,
        trust_fp: normal.trusted,
        lt_count: count,
        lt_chain: head,
    };
    assert_eq!(verdict(&written, &normal, &lt), Verdict::Stale);
    assert_eq!(verdict(&written, &trust, &lt), Verdict::Ours);
}

#[test]
fn removal_counters_bump_exactly_one_and_stale_keeps_the_file() {
    let dir = std::env::temp_dir().join(format!("tenyak-prefixdisk-rm-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("entry-0000000000000001.tpx");
    fs::write(&path, b"x").unwrap();
    let entry = |uid: u64| DiskEntry {
        uid,
        path: path.clone(),
        file_bytes: 4096,
        created_unix: 0,
        stamp: 0,
        tokens: vec![1],
        calls: vec![],
        aux_banks: vec![],
        snap_bytes: 0,
        ranges: vec![],
        points: vec![],
    };
    let mut entries = vec![entry(1)];
    let mut used = 4096u64;
    let mut stats = DiskStats::default();

    // stale: dropped from the index, file kept, only `stale` moves
    remove_from(&mut entries, &mut used, &mut stats, 1, &path, false, Removal::Stale);
    assert!(path.exists(), "a stale entry is never unlinked automatically");
    assert!(entries.is_empty());
    assert_eq!(used, 0);
    assert_eq!((stats.stale, stats.stale_bytes, stats.corrupt, stats.fingerprint_mismatches), (1, 4096, 0, 0));

    // foreign: the same, with the mismatch counter
    let mut entries = vec![entry(2)];
    let mut used = 4096u64;
    let mut stats = DiskStats::default();
    remove_from(&mut entries, &mut used, &mut stats, 2, &path, false, Removal::Foreign);
    assert!(path.exists(), "another model's entry is never unlinked");
    assert_eq!((stats.stale, stats.corrupt, stats.fingerprint_mismatches), (0, 0, 1));

    // corrupt: unlinked, and counted as corrupt
    let mut entries = vec![entry(3)];
    let mut used = 4096u64;
    let mut stats = DiskStats::default();
    remove_from(&mut entries, &mut used, &mut stats, 3, &path, true, Removal::Corrupt);
    assert!(!path.exists());
    assert_eq!((stats.stale, stats.corrupt, stats.expired), (0, 1, 0));

    // expired: unlinked, and counted as expired
    fs::write(&path, b"x").unwrap();
    let mut stats = DiskStats::default();
    remove_from(&mut vec![entry(4)], &mut 4096, &mut stats, 4, &path, true, Removal::Expired);
    assert!(!path.exists());
    assert_eq!((stats.corrupt, stats.expired), (0, 1));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn dir_lock_shared_blocks_exclusive_and_a_downgrade_frees_it() {
    let dir = std::env::temp_dir().join(format!("tenyak-prefixdisk-lock-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // a tier holds the lock shared
    let a = open_dir_lock(&dir).unwrap();
    flock(&a, libc::LOCK_SH).unwrap();
    // a prune on a second descriptor is refused, exactly as for another process
    let b = open_dir_lock(&dir).unwrap();
    let err = flock(&b, libc::LOCK_EX | libc::LOCK_NB).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::WouldBlock);
    // two shared holders do not conflict
    flock(&b, libc::LOCK_SH).unwrap();
    drop(b);
    drop(a);

    // a pruner takes it exclusively, then downgrades
    let c = open_dir_lock(&dir).unwrap();
    flock(&c, libc::LOCK_EX | libc::LOCK_NB).unwrap();
    let d = open_dir_lock(&dir).unwrap();
    assert_eq!(
        flock(&d, libc::LOCK_EX | libc::LOCK_NB).unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
    flock(&c, libc::LOCK_SH).unwrap();
    // after the downgrade a second shared lock succeeds and no prune can
    flock(&d, libc::LOCK_SH).unwrap();
    assert_eq!(
        flock(&d, libc::LOCK_EX | libc::LOCK_NB).unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
    drop(c);
    drop(d);

    // the lock file is never unlinked, so every open shares one inode
    assert!(dir.join(LOCK_FILE).exists());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn direct_alignment_rejects_unaligned_without_fallback() {
    assert!(check_direct_alignment(4096 as *const u8, 4096, 0).is_ok());
    assert!(check_direct_alignment(4097 as *const u8, 4096, 0).is_err());
    assert!(check_direct_alignment(4096 as *const u8, 4095, 0).is_err());
    assert!(check_direct_alignment(4096 as *const u8, 4096, 512).is_err());
}

mod bufspec_c4_tests {
    //! CPU only: the disk tier's pinned staging ring.
    use super::super::io::PinnedRing;
    use super::super::{RING_SLOTS, RING_SLOT_BYTES, SMALL_RING_SLOT_BYTES};

    /// One aligned pinned slot per ring position: 4 MiB below a 512 MiB disk
    /// budget, 64 MiB above it.
    #[test]
    fn bufspec_prefix_disk_ring_table() {
        for (count, slot_bytes) in [(RING_SLOTS, SMALL_RING_SLOT_BYTES), (RING_SLOTS, RING_SLOT_BYTES)] {
            let ctx = format!("count={count} slot={slot_bytes}");
            let table = PinnedRing::specs(count, slot_bytes);
            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
            assert_eq!(table.rows().len(), count, "{ctx}");
            for (i, row) in table.rows().iter().enumerate() {
                assert_eq!(row.key(), ("staging", Some(i)), "{ctx}");
                assert_eq!(row.backing, tenyak_cuda::bufspec::BufBacking::Pinned, "{ctx}");
                assert_eq!(row.spec.bytes, slot_bytes, "{ctx}");
            }
            assert_eq!(
                table.total(tenyak_cuda::bufspec::BufBacking::Pinned).unwrap(),
                count * slot_bytes,
                "{ctx}"
            );
            assert_eq!(table.committed().unwrap(), 0, "{ctx}");
        }
    }
}
