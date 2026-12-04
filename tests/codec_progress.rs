use nscomp::codec::{
    compress_bytes_with_progress, decompress_bytes_with_progress, is_cancelled, request_cancel,
    reset_cancel, CompressMode,
};
use std::sync::Mutex;
use std::time::Duration;

fn repeated_input(len: usize, repeated: usize, mask: u8) -> Vec<u8> {
    let mut state = 0x4ab3_ad79_4fc0_129fu64;
    let mut input = Vec::with_capacity(len);
    for _ in 0..len {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        input.push((state as u8) & mask);
    }
    input.copy_within(..repeated, len - repeated);
    input
}

#[test]
fn block_progress_stays_ordered_and_final_lrm_progress_can_cancel() {
    let block_size = 64 * 1024;
    let mut input = vec![b'a'; block_size * 3];
    input[block_size..block_size * 2].fill(b'b');
    input[block_size * 2..].fill(b'c');

    let events = Mutex::new(Vec::new());
    let record_progress = |done_blocks, total_blocks, done_bytes, total_bytes| {
        if done_blocks == 1 {
            std::thread::sleep(Duration::from_millis(30));
        }
        events
            .lock()
            .unwrap()
            .push((done_blocks, total_blocks, done_bytes, total_bytes));
    };
    let expected = (1..=3)
        .map(|done| (done, 3, done * block_size, input.len()))
        .collect::<Vec<_>>();

    let (encoded, _) =
        compress_bytes_with_progress(&input, CompressMode::Lzp, block_size, record_progress);
    assert_eq!(*events.lock().unwrap(), expected);
    events.lock().unwrap().clear();
    assert_eq!(
        decompress_bytes_with_progress(&encoded, record_progress).unwrap(),
        input
    );
    assert_eq!(*events.lock().unwrap(), expected);

    let input = repeated_input(1024 * 1024, 240 * 1024, 127);
    let events = Mutex::new(Vec::new());
    let (encoded, _) = compress_bytes_with_progress(
        &input,
        CompressMode::Ultra,
        64 * 1024,
        |done_blocks, total_blocks, done_bytes, total_bytes| {
            events
                .lock()
                .unwrap()
                .push((done_blocks, total_blocks, done_bytes, total_bytes));
        },
    );
    let events = events.into_inner().unwrap();
    let first = events.first().unwrap();
    let last = events.last().unwrap();
    assert!(first.3 < last.3, "expected both LRM passes");
    assert_eq!((last.0, last.2), (last.1, last.3));
    for pair in events.windows(2) {
        let (before, after) = (pair[0], pair[1]);
        assert!(before.0 * after.1 <= after.0 * before.1, "{pair:?}");
        assert!(
            before.2 as u64 * after.3 as u64 <= after.2 as u64 * before.3 as u64,
            "{pair:?}"
        );
    }
    assert_eq!(
        decompress_bytes_with_progress(&encoded, |_, _, _, _| {}).unwrap(),
        input
    );

    let block_size = 1024 * 1024;
    let repeated = 112 * 1024;
    let input = repeated_input(3 * block_size, repeated, 255);

    let final_size = Mutex::new(None);
    let (encoded, stats) = compress_bytes_with_progress(
        &input,
        CompressMode::Ultra,
        block_size,
        |done_blocks, total_blocks, done_bytes, total_bytes| {
            if done_blocks == total_blocks && done_bytes == total_bytes {
                *final_size.lock().unwrap() = Some(total_bytes);
                request_cancel();
            }
        },
    );
    let cancelled = is_cancelled();
    reset_cancel();
    assert!(cancelled);
    assert_eq!(stats.raw, 3);
    assert_eq!(
        final_size.into_inner().unwrap(),
        Some(input.len() - repeated)
    );
    assert!(encoded.is_empty());

    let path = std::env::temp_dir().join(format!("nscomp-list-cancel-{}.tar.gz", std::process::id()));
    let output = std::fs::File::create(&path).unwrap();
    let gzip = flate2::write::GzEncoder::new(output, flate2::Compression::fast());
    let tar = tar::Builder::new(gzip);
    tar.into_inner().unwrap().finish().unwrap();
    assert!(nscomp::archive::list_any_archive(&path, None).is_ok());
    request_cancel();
    let listed = nscomp::archive::list_any_archive(&path, None);
    reset_cancel();
    std::fs::remove_file(path).unwrap();
    assert!(listed.unwrap_err().contains("Операция отменена"));
}
