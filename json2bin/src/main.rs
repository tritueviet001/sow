use std::ffi::c_float;
use std::fs::{File, remove_file, rename};
use std::{cmp, thread};
use std::sync::mpsc;
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, Write, SeekFrom};
use std::sync::mpsc::Sender;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;
use clap::Parser;
use indicatif::{ProgressBar, ProgressStyle, MultiProgress};
use serde::Deserialize;
use bytemuck::cast_slice;
use primes::is_prime;
use rwkv_tokenizer;

// Use mimalloc as the global allocator for better performance
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

const MAGIC_HDR: &str = "MMIDIDX\x00\x00";
const VERSION: [u8; 8] = [1u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8];
const DTYPE: [u8; 1] = [8u8];
const VEC_STEP: usize = 1024 * 1024;
const INITIAL_DOC_CAPACITY: usize = 100_000; // Pre-allocate vector capacity
const BUF_CAPACITY: usize = 256 * 1024; // 256KB buffer for I/O

#[derive(Deserialize, Debug)]
struct Jsonline<'a> {
    text: &'a str,  // Use borrowed str to avoid allocation
}

#[derive(Parser, Debug)]
#[command(version, about, long_about = None)]
struct Args {
    /// Jsonlines file to read
    #[arg(short, long)]
    input: PathBuf,

    /// Output directory for binidx files
    #[arg(short, long, required = false, default_value = "-")]
    output_dir: PathBuf,

    /// Number of threads
    #[arg(short, long, required = false, default_value = "8")]
    thread: u16,

    /// Verbosity
    #[arg(short, long, action)]
    verbose: bool,

    /// Context Length
    #[arg(short, long, required = false, default_value = "4096")]
    context_length: usize,

    /// Disable progress bar
    #[arg(long, action)]
    no_progress: bool,

    /// Vocab file for the World tokenizer. Omit to use the copy compiled into rwkv-tokenizer.
    #[arg(long)]
    vocab: Option<PathBuf>,

    /// Text appended to every document before tokenizing (after the "text" field).
    /// Default matches sow_math_prepare.py: "\n\n" then the end-of-doc token 0.
    #[arg(long, default_value = "\n\n")]
    doc_suffix: String,

    /// Shuffle the documents with this seed. 0 = keep file order.
    /// Required for corpora emitted in enumeration order (see the sow-math README).
    #[arg(long, default_value = "42")]
    shuffle_seed: u64,
}

#[derive(Debug)]
struct Metadata {
    index: u16,
    doc_length: u64,
    doc_sizes: Vec<u32>,
    bytes_counter: usize,
    tokens_counter: usize,
    performance: f32,
}

/// Parse a JSON line and extract the text field using simd-json
#[inline(always)]
fn parse_jsonline<'a>(line: &'a mut [u8]) -> Option<&'a str> {
    // Use simd-json for faster parsing
    let parsed: Jsonline = simd_json::from_slice(line).ok()?;
    Some(parsed.text)
}

/// Deterministic Fisher-Yates permutation of `0..n`, driven by splitmix64.
///
/// The caller treats seed 0 as "keep file order", so any non-zero seed reached here must produce a
/// real permutation. Lemire's multiply-shift picks the swap partner: branch-free, and its bias is
/// far below anything a shuffle can detect.
fn shuffle_indices(n: usize, seed: u64) -> Vec<u32> {
    assert!(n <= u32::MAX as usize, "more documents than a u32 index can hold");
    let mut idx: Vec<u32> = (0..n as u32).collect();
    let mut state = seed;
    let mut next = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for i in (1..n).rev() {
        let j = (((next() as u128) * (i as u128 + 1)) >> 64) as usize;
        idx.swap(i, j);
    }
    idx
}

fn json2bin(thread_index: u16, max_threads: u16, tx: Sender<Metadata>, filename: &str,
            output_dir: &Path, tokenizer: &rwkv_tokenizer::WorldTokenizer, suffix_tokens: &[u16],
            multi_progress: Option<MultiProgress>) {
    let input = PathBuf::from(filename);
    let mut file_in = File::open(input.clone()).expect("couldn't open file");
    let filename = format!("{}_{}", input.file_stem().unwrap().to_str().unwrap(), thread_index);
    let file_path_bin = output_dir.join(format!("{filename}.bin"));
    let file_bin = File::create(file_path_bin).expect("couldn't open file");

    let mut doc_length: u64 = 0;
    // Pre-allocate vector with estimated capacity
    let mut doc_sizes: Vec<u32> = Vec::with_capacity(INITIAL_DOC_CAPACITY);
    // Use larger buffer for better I/O performance
    let mut file_bin_writer = BufWriter::with_capacity(BUF_CAPACITY, file_bin);

    let file_size = file_in.metadata().unwrap().len();
    // Each thread owns the lines whose FIRST byte falls in [start_position, end_position).
    // The last thread has no upper bound, so a file size that is not divisible by the thread count
    // still has its tail read.
    let start_position = file_size / max_threads as u64 * thread_index as u64;
    let end_position = if thread_index + 1 == max_threads {
        u64::MAX
    } else {
        file_size / max_threads as u64 * (thread_index as u64 + 1)
    };
    let current_position = file_in.seek(SeekFrom::Start(start_position)).unwrap();
    assert_eq!(start_position, current_position);
    
    let mut bytes_counter: usize = 0;
    let mut tokens_counter: usize = 0;
    let file_size_per_thread = file_size / max_threads as u64;
    let progress_update_interval = (file_size_per_thread / 100).max(1);
    let mut last_update_bytes: u64 = 0;
    
    // Set up progress bar with less frequent updates
    let pbar = if let Some(mp) = multi_progress {
        let pb = mp.add(ProgressBar::new(file_size_per_thread));
        pb.set_style(
            ProgressStyle::default_bar()
                .template("[{elapsed_precise}] {bar:40.cyan/blue} {bytes}/{total_bytes} ({eta})")
                .expect("Failed to create progress bar style: invalid template")
                .progress_chars("##-"),
        );
        Some(pb)
    } else {
        None
    };
    
    // Use larger buffer for reading
    let mut buf_reader = BufReader::with_capacity(BUF_CAPACITY, file_in);
    let mut line_buf = Vec::with_capacity(BUF_CAPACITY); // Pre-allocate line buffer to match reader capacity
    let start = Instant::now();
    
    let mut abs_pos: u64 = start_position;

    // Start at the first line boundary at or after start_position. When the boundary lands exactly
    // on a line start, that line is ours and must NOT be skipped -- looking at the byte before the
    // boundary is what tells the two cases apart. (Upstream unconditionally discarded a line here,
    // which silently dropped one document per boundary that coincided with a line start; with 8
    // aligned lines and 4 threads it kept 5 of 8 documents.)
    if thread_index != 0 {
        line_buf.clear();
        buf_reader.seek(SeekFrom::Start(start_position - 1)).unwrap();
        let mut prev = [0u8; 1];
        let on_boundary = buf_reader.read_exact(&mut prev).is_ok() && prev[0] == b'\n';
        if !on_boundary {
            // start_position is mid-line: that line began before us and belongs to the thread above.
            let byte_read = buf_reader.read_until(b'\n', &mut line_buf).unwrap_or(0);
            if byte_read == 0 {
                // Empty segment, send empty result
                let metadata = Metadata {
                    index: thread_index,
                    doc_length: 0,
                    doc_sizes: Vec::new(),
                    bytes_counter: 0,
                    tokens_counter: 0,
                    performance: 0.0,
                };
                tx.send(metadata).unwrap();
                return;
            }
            bytes_counter += line_buf.len();
            abs_pos += line_buf.len() as u64;
        }
    }
    
    // Pre-allocate token buffer
    let mut token_buf: Vec<u16> = Vec::with_capacity(4096);
    
    loop {
        // Stop before the first line that belongs to the next thread.
        if abs_pos >= end_position {
            break;
        }

        line_buf.clear();
        let byte_read = buf_reader.read_until(b'\n', &mut line_buf).unwrap_or(0);
        
        if byte_read == 0 {
            break; // EOF
        }
        
        let line_length = line_buf.len();
        bytes_counter += line_length;
        abs_pos += line_length as u64;
        
        // Parse JSON and tokenize
        if let Some(text) = parse_jsonline(&mut line_buf) {
            doc_length += 1;
            
            // Reuse token buffer
            token_buf.clear();
            token_buf.extend(tokenizer.encode(text));
            token_buf.extend_from_slice(suffix_tokens);
            token_buf.push(0);
            
            tokens_counter += token_buf.len();
            let token_bytes: &[u8] = cast_slice(&token_buf);
            file_bin_writer.write_all(token_bytes).expect("Can't write");
            doc_sizes.push(token_buf.len() as u32);
        }
        
        // Update progress bar less frequently
        if let Some(ref pb) = pbar {
            if bytes_counter as u64 - last_update_bytes >= progress_update_interval {
                pb.set_position(cmp::min(bytes_counter as u64, file_size_per_thread));
                last_update_bytes = bytes_counter as u64;
            }
        }
    }
    
    // Final progress update
    if let Some(pb) = pbar {
        pb.finish_and_clear();
    }
    
    let elapsed = start.elapsed();
    let performance = bytes_counter as f32 / elapsed.as_secs_f32() / (1024 * 1024) as f32;
    file_bin_writer.flush().unwrap();
    
    let metadata = Metadata {
        index: thread_index,
        doc_length,
        doc_sizes,
        bytes_counter,
        tokens_counter,
        performance,
    };
    tx.send(metadata).unwrap();
}

fn main() {
    let (tx, rx) = mpsc::channel();
    let mut results: HashMap<u16, Metadata> = HashMap::new();
    println!("Jsonl converter to RWKV binidx file format (optimized)");
    let args = Args::parse();

    let root_filename = args.input.file_stem().unwrap().to_str().unwrap();
    let filename = args.input.to_str().unwrap();
    let output_dir = if args.output_dir.to_str().unwrap() == "-" {
        args.input.parent().unwrap().to_path_buf()
    } else {
        args.output_dir.clone()
    };
    // The writer threads used to derive their own output dir from the input path, which silently
    // wrote the part files somewhere else whenever -o pointed elsewhere. Resolve it once, here.
    std::fs::create_dir_all(&output_dir).expect("couldn't create output directory");
    let threads_number = args.thread;
    let verbose = args.verbose;
    let context_length = args.context_length;
    let show_progress = !args.no_progress;

    // One tokenizer for every thread: loading the 65k-line vocab per thread costs ~0.1s each.
    let vocab_str = args.vocab.as_ref().map(|p| p.to_str().unwrap().to_owned());
    let tokenizer = match rwkv_tokenizer::WorldTokenizer::new(vocab_str.as_deref()) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("couldn't load vocab {:?}: {e}", vocab_str);
            std::process::exit(1);
        }
    };
    if let Some(v) = &args.vocab {
        println!("Tokenizer vocab: {} ({} tokens)", v.display(), tokenizer.vocab_size());
    }
    // Pre-tokenize the suffix once; appending the raw string per document would re-encode it 8M times.
    let suffix_tokens: Vec<u16> = if args.doc_suffix.is_empty() {
        Vec::new()
    } else {
        tokenizer.encode(&args.doc_suffix)
    };

    let multi_progress = if show_progress {
        Some(MultiProgress::new())
    } else {
        None
    };

    let start = Instant::now();
    thread::scope(|scope| {
        for thread_index in 0..threads_number {
            let tx_ = tx.clone();
            let mp_ = multi_progress.clone();
            let dir_ = output_dir.as_path();
            let tok_ = &tokenizer;
            let suffix_ = suffix_tokens.as_slice();
            scope.spawn(move || {
                json2bin(thread_index, threads_number, tx_, filename, dir_, tok_, suffix_, mp_);
            });
        }
    });
    
    for (index, metadata) in rx.iter().enumerate() {
        if verbose {
            println!("Thread {}: {:.2}MB/s", metadata.index, metadata.performance);
        }
        results.insert(metadata.index, metadata);
        if index as u16 >= (threads_number - 1) {
            break;
        }
    }
    
    println!("Merging binidx data...");
    let mut document_length_all: u64 = 0;
    let mut bytes_counter_all: usize = 0;
    let mut tokens_counter_all: usize = 0;
    
    for index in 0..threads_number {
        document_length_all += results[&index].doc_length;
        bytes_counter_all += results[&index].bytes_counter;
        tokens_counter_all += results[&index].tokens_counter;
    }

    // Part files are concatenated in thread order, so flattening the per-thread doc sizes the same
    // way gives every document one global id -- and that id is what the shuffle permutes.
    let mut doc_sizes_all: Vec<u32> = Vec::with_capacity(document_length_all as usize);
    for index in 0..threads_number {
        doc_sizes_all.extend_from_slice(&results[&index].doc_sizes);
    }
    let n_docs = doc_sizes_all.len();

    // None = emit in file order (the upstream streaming fast path, no extra memory).
    // Some(perm) = emit document perm[i] at output slot i.
    let order: Option<Vec<u32>> = if args.shuffle_seed == 0 {
        None
    } else {
        Some(shuffle_indices(n_docs, args.shuffle_seed))
    };
    let sizes_out: Vec<u32> = match &order {
        None => doc_sizes_all.clone(),
        Some(p) => p.iter().map(|&i| doc_sizes_all[i as usize]).collect(),
    };
    if order.is_some() {
        println!("Shuffling {n_docs} documents (seed {})", args.shuffle_seed);
    }

    // Write index file
    let file_idx = output_dir.join(format!("{root_filename}.idx"));
    let file_idx_out = File::create(&file_idx).expect("couldn't open file");
    let mut buf_idx_writer: BufWriter<File> = BufWriter::with_capacity(BUF_CAPACITY, file_idx_out);
    
    buf_idx_writer.write_all(MAGIC_HDR.as_bytes()).expect("Can't write");
    buf_idx_writer.write_all(cast_slice(&VERSION)).expect("Can't write");
    buf_idx_writer.write_all(cast_slice(&DTYPE)).expect("Can't write");
    buf_idx_writer.write_all(cast_slice(&[document_length_all])).expect("Can't write");
    buf_idx_writer.write_all(cast_slice(&[document_length_all + 1])).expect("Can't write");

    // Doc sizes in chunks, in *output* order, so the index describes the bin we are about to write.
    for chunk in sizes_out.chunks(VEC_STEP) {
        buf_idx_writer.write_all(cast_slice(chunk)).expect("Can't write");
    }
    buf_idx_writer.flush().unwrap();
    
    // Write pointers
    buf_idx_writer.write_all(cast_slice(&[0u64])).expect("Can't write");
    let mut last_pointer: u64 = 0;
    for (i, &size) in sizes_out.iter().enumerate() {
        if i + 1 == n_docs {
            break;
        }
        let pointer = last_pointer + 2 * size as u64;
        buf_idx_writer.write_all(cast_slice(&[pointer])).expect("Can't write");
        last_pointer = pointer;
    }
    
    // Write document indices
    for i in 0..document_length_all + 1 {
        buf_idx_writer.write_all(cast_slice(&[i])).expect("Can't write");
    }
    buf_idx_writer.flush().unwrap();

    let bin_out = output_dir.join(format!("{root_filename}.bin"));

    match &order {
        // No shuffle: concatenate the parts onto part 0 and rename. Fully streaming.
        None => {
            let file_bin = output_dir.join(format!("{root_filename}_0.bin"));
            let file_bin_out = File::options()
                .append(true)
                .open(&file_bin)
                .expect("couldn't open file");
            let mut buf_bin_writer = BufWriter::with_capacity(BUF_CAPACITY, file_bin_out);
            
            for index in 1..threads_number {
                let file_x_bin = output_dir.join(format!("{root_filename}_{index}.bin"));
                let file_bin_in = File::open(&file_x_bin).expect("couldn't open file");
                let file_size = file_bin_in.metadata().unwrap().len();
                let buf_reader = BufReader::with_capacity(BUF_CAPACITY, file_bin_in);
                let mut part_reader = buf_reader.take(file_size);
                std::io::copy(&mut part_reader, &mut buf_bin_writer).unwrap();
                buf_bin_writer.flush().unwrap();
                remove_file(&file_x_bin).expect("couldn't remove file");
            }
            
            drop(buf_bin_writer); // Ensure file is closed before rename
            rename(&file_bin, &bin_out).unwrap();
        }
        // Shuffled: documents come out in random order, so each one is copied from its own offset.
        // The parts are logically one stream; doc_offsets maps a doc id to its byte range in it.
        // Costs one seek+read per document (~1-2us warm) on top of the sequential write.
        Some(perm) => {
            let mut doc_offsets: Vec<u64> = Vec::with_capacity(n_docs + 1);
            let mut acc: u64 = 0;
            doc_offsets.push(0);
            for &s in &doc_sizes_all {
                acc += 2 * s as u64;
                doc_offsets.push(acc);
            }
            // byte length of each part, and where it starts in the logical stream
            let mut part_start: Vec<u64> = Vec::with_capacity(threads_number as usize + 1);
            let mut part_acc: u64 = 0;
            for index in 0..threads_number {
                part_start.push(part_acc);
                part_acc += 2 * results[&index].tokens_counter as u64;
            }
            part_start.push(part_acc);

            // Map the parts instead of seeking into them: the shuffled emit reads documents in
            // random order, and one syscall per document costs ~6 minutes over 8M docs, while a
            // memcpy out of a mapping costs well under a second.
            let mut maps: Vec<Option<memmap2::Mmap>> = Vec::with_capacity(threads_number as usize);
            for index in 0..threads_number {
                let p = output_dir.join(format!("{root_filename}_{index}.bin"));
                let f = File::open(&p).expect("couldn't open file");
                let len = f.metadata().unwrap().len();
                // A thread that owned no lines leaves a 0-byte part, which cannot be mapped. No
                // document ever points into one, so None here is never dereferenced.
                let m = if len == 0 {
                    None
                } else {
                    // SAFETY: the part files are complete and are not written again; they are
                    // removed only after these mappings are dropped.
                    Some(unsafe { memmap2::Mmap::map(&f).expect("couldn't mmap part file") })
                };
                maps.push(m);
            }

            let file_bin_out = File::create(&bin_out).expect("couldn't open file");
            let mut w = BufWriter::with_capacity(BUF_CAPACITY, file_bin_out);
            for &di in perm.iter() {
                let di = di as usize;
                let start = doc_offsets[di];
                let len = (doc_offsets[di + 1] - start) as usize;
                // part_start[0] == 0 <= start, so partition_point is >= 1
                let t = part_start.partition_point(|&s| s <= start) - 1;
                let local = (start - part_start[t]) as usize;
                let m = maps[t].as_ref().expect("no part file holds this document");
                w.write_all(&m[local..local + len]).unwrap();
            }
            w.flush().unwrap();
            drop(w);
            drop(maps);

            for index in 0..threads_number {
                remove_file(output_dir.join(format!("{root_filename}_{index}.bin")))
                    .expect("couldn't remove file");
            }
        }
    }
    
    let elapsed = start.elapsed();
    
    // Calculate magic prime
    let mut magic_prime: usize = 0;
    if tokens_counter_all > context_length * 3 {
        let n_chunk = (tokens_counter_all / context_length) - 1;
        for i in (0..n_chunk).rev() {
            if i % 3 == 2 && is_prime(i as u64) {
                magic_prime = i;
                break;
            }
        }
    }
    
    let throughput = bytes_counter_all as f32 / elapsed.as_secs_f32() / (1024.0 * 1024.0);
    
    println!("\nResults:");
    println!("- Output files:  {}/{{{root_filename}.bin,{root_filename}.idx}}", output_dir.to_str().unwrap());
    println!("- Bytes read: {} ({:.2}MB)", bytes_counter_all, bytes_counter_all as f32 / (1024.0 * 1024.0));
    println!("- Tokens written: {}", tokens_counter_all);
    if tokens_counter_all > 0 {
        println!("- Bytes/tokens: {:.2}", bytes_counter_all as c_float / tokens_counter_all as c_float);
    } else {
        println!("- Bytes/tokens: N/A (no tokens written)");
    }
    println!("- Elapsed time: {:.2?}", elapsed);
    println!("- Performance: {:.2}MB/s", throughput);
    println!("- Magic prime: {} for context length {}", magic_prime, context_length);
}
