//! CPU-only unit tests for the disk spill tier.

use std::fs;
use std::path::PathBuf;

use crate::fingerprint::LtChain;
use crate::prefix::CachePoint;

use super::format::{compute_layout, decode_header, encode_header, HeaderLayout};
use super::index::{remove_from, Removal};
use super::io::check_direct_alignment;
use super::{flock, older_is_stale, open_dir_lock, verdict, DiskEntry, DiskStats, HeaderErr, HeaderIdent, StoreIdentity, Verdict, WriterIdentity, LOCK_FILE, MAGIC};

fn writer_ident() -> WriterIdentity {
    WriterIdentity { fingerprint: [0xABu8; 32], model_fp: [0xCDu8; 32], trust_fp: [0xEFu8; 32] }
}

fn encoded_header() -> (Vec<u8>, HeaderLayout) {
    let tokens = vec![10u32, 20, 30, 40, 50];
    let calls = vec![3, 5];
    let sizes = vec![1024usize, 5000, 0];
    let snap_bytes = 6000usize;
    let meta = crate::runner::encode_u32_slice(&[111, 222]);
    let pts_meta = vec![(5usize, CachePoint::LiveEnd, 5usize, Some(99u32), meta.as_slice(), 42u64)];
    let mut layout = compute_layout(tokens.len(), calls.len(), &sizes, snap_bytes, &pts_meta);
    layout.ranges[0].chunk_checksums[0] = 0x1111;
    layout.ranges[1].chunk_checksums[0] = 0x2222;
    layout.points[0].chunk_checksums[0] = 0x3333;
    let encoded = encode_header(
        &writer_ident(),
        3,
        &[0x77u8; 32],
        7,
        1_700_000_000,
        5,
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
    // a 120-byte v2 buffer is Older(2), not Corrupt, and carries #98's model digest
    let mut v2 = vec![0u8; 120];
    v2[0..8].copy_from_slice(&MAGIC);
    v2[8..12].copy_from_slice(&2u32.to_le_bytes());
    v2[24..56].copy_from_slice(&[0x5Au8; 32]);
    match decode_header(&v2, PathBuf::from("entry.tpx"), 120) {
        Err(HeaderErr::Older { ver, v2_model, file_bytes }) => {
            assert_eq!(ver, 2);
            assert_eq!(v2_model, Some([0x5Au8; 32]));
            assert_eq!(file_bytes, 120);
        }
        other => panic!("expected Older(2), got {}", match other {
            Ok(_) => "a decoded header".to_string(),
            Err(e) => format!("{e:?}"),
        }),
    }
    // a truncated v2 buffer cannot carry the fingerprint: Corrupt, never a panic
    assert!(matches!(
        decode_header(&v2[..40], PathBuf::from("entry.tpx"), 40),
        Err(HeaderErr::Corrupt(_))
    ));
    // ver 0 is corrupt
    let mut zero = v2.clone();
    zero[8..12].copy_from_slice(&0u32.to_le_bytes());
    assert!(matches!(decode_header(&zero, PathBuf::from("entry.tpx"), 120), Err(HeaderErr::Corrupt(_))));
    // an older layout that is not v2 has no model digest to compare
    let mut v1 = v2.clone();
    v1[8..12].copy_from_slice(&1u32.to_le_bytes());
    assert!(matches!(
        decode_header(&v1, PathBuf::from("entry.tpx"), 120),
        Err(HeaderErr::Older { ver: 1, v2_model: None, .. })
    ));
    // ver 4 is Newer, whatever its header_region_bytes says
    let (encoded, layout) = encoded_header();
    let mut newer = encoded.clone();
    newer[8..12].copy_from_slice(&4u32.to_le_bytes());
    newer[16..24].copy_from_slice(&0xdead_beefu64.to_le_bytes());
    assert!(matches!(
        decode_header(&newer, PathBuf::from("entry.tpx"), layout.total_file_bytes),
        Err(HeaderErr::Newer(4))
    ));
    // a v3 header with a garbage header_region_bytes is still Corrupt
    let mut bogus = encoded.clone();
    bogus[16..24].copy_from_slice(&0xdead_beefu64.to_le_bytes());
    assert!(matches!(
        decode_header(&bogus, PathBuf::from("entry.tpx"), layout.total_file_bytes),
        Err(HeaderErr::Corrupt(_))
    ));
    // the caller maps an older layout by its v2 model digest
    let me = StoreIdentity { model: [0x5Au8; 32], full: [1; 32], trusted: [2; 32], trust: false };
    assert!(older_is_stale(Some([0x5Au8; 32]), &me));
    assert!(!older_is_stale(Some([0x5Bu8; 32]), &me));
    assert!(!older_is_stale(None, &me));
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
        head_rows: 0,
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
