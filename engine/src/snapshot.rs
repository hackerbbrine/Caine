//! Brain persistence: dump the whole brain (connectivity, dynamics, learned
//! weights, RNG) to a file and resume from it, so learning survives a restart.
//! Flat little-endian binary; no external format deps.

use crate::brain::{BrainScalars, BrainState, Connectivity};
use crate::circuit::Region;
use std::io::{self, Read, Write};

const MAGIC: u32 = 0x5053_4e43; // "CNSP"
// v2 adds short-term depression (std_u, std_tau_rec + per-neuron resources).
// v3 adds tau_syn_slow (synaptic decay of memory cells, types 2/3).
// v4 adds the per-synapse learning-rate mask and the region map (named neuron
// ranges of an assembled brain).
// v5 appends, after the region table, the receptor-mode flag and the slow
// (NMDA) synaptic current `i_slow` (receptor-based synapses).
// Older files still load exactly as they ran: they have no memory cells, v1
// files have STD off with full resources, and pre-v4 files learn everywhere at
// the global rate (mask all 1) with no named regions, and pre-v5 files run the
// legacy post-type synapses (receptor mode off, i_slow all 0).
const VERSION: u32 = 5;

/// Everything needed to reconstruct a running brain.
pub struct Snapshot {
    pub n: u32,
    pub seed: u64,
    pub scalars: BrainScalars,
    pub type_id: Vec<u32>,
    pub positions: Vec<[f32; 3]>,
    pub offsets: Vec<u32>,
    pub pre_index: Vec<u32>,
    pub state: BrainState,
    pub regions: Vec<Region>,
}

impl Snapshot {
    pub fn connectivity(&self) -> Connectivity {
        Connectivity {
            offsets: self.offsets.clone(),
            pre_index: self.pre_index.clone(),
            weight: self.state.weight.clone(),
        }
    }
}

fn wu32(w: &mut impl Write, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn wu64(w: &mut impl Write, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn wf32(w: &mut impl Write, v: f32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn wslice<T: bytemuck::Pod>(w: &mut impl Write, s: &[T]) -> io::Result<()> {
    w.write_all(bytemuck::cast_slice(s))
}

/// Save atomically: the snapshot is written to `path.tmp` and synced, the
/// current `path` (if any) is kept as `path.bak`, and only then is the new file
/// renamed over `path`. A crash or kill at any point leaves `path` either the
/// previous complete snapshot or the new complete one — never a truncated file.
pub fn save(
    path: &str,
    n: u32,
    seed: u64,
    sc: &BrainScalars,
    type_id: &[u32],
    positions: &[[f32; 3]],
    conn: &Connectivity,
    state: &BrainState,
    regions: &[Region],
) -> io::Result<()> {
    let tmp = format!("{path}.tmp");
    let bak = format!("{path}.bak");
    let written = (|| {
        let f = std::fs::File::create(&tmp)?;
        let mut w = io::BufWriter::new(f);
        write_body(&mut w, n, seed, sc, type_id, positions, conn, state, regions)?;
        w.into_inner().map_err(|e| e.into_error())?.sync_all()
    })();
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    // Keep the previous snapshot as .bak without ever removing `path`: a hard
    // link (or, where links aren't supported, a copy) of the old file.
    if std::path::Path::new(path).exists() {
        match std::fs::remove_file(&bak) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
            _ => {}
        }
        if std::fs::hard_link(path, &bak).is_err() {
            std::fs::copy(path, &bak)?;
        }
    }
    // rename replaces an existing `path` in one step (MoveFileEx on Windows)
    std::fs::rename(&tmp, path)
}

#[allow(clippy::too_many_arguments)]
fn write_body(
    w: &mut impl Write,
    n: u32,
    seed: u64,
    sc: &BrainScalars,
    type_id: &[u32],
    positions: &[[f32; 3]],
    conn: &Connectivity,
    state: &BrainState,
    regions: &[Region],
) -> io::Result<()> {
    let mut w = w;
    let e = state.weight.len() as u32;

    wu32(&mut w, MAGIC)?;
    wu32(&mut w, VERSION)?;
    wu32(&mut w, n)?;
    wu32(&mut w, e)?;
    wu64(&mut w, seed)?;

    for v in [
        sc.dt, sc.syn_scale, sc.tau_syn, sc.tau_ou, sc.bg_mu, sc.bg_sigma,
        sc.tau_pre, sc.tau_post, sc.tau_elig, sc.a_plus, sc.a_minus, sc.lr, sc.w_max,
    ] {
        wf32(&mut w, v)?;
    }
    wu32(&mut w, sc.plastic as u32)?;
    wf32(&mut w, sc.std_u)?;
    wf32(&mut w, sc.std_tau_rec)?;
    wf32(&mut w, sc.tau_syn_slow)?;

    wslice(&mut w, type_id)?;
    wslice(&mut w, positions)?;
    wslice(&mut w, &conn.offsets)?;
    wslice(&mut w, &conn.pre_index)?;
    wslice(&mut w, &state.v)?;
    wslice(&mut w, &state.u)?;
    wslice(&mut w, &state.i_syn)?;
    wslice(&mut w, &state.i_bg)?;
    wslice(&mut w, &state.rng_state)?;
    wslice(&mut w, &state.spike)?;
    wslice(&mut w, &state.weight)?;
    wslice(&mut w, &state.pre_trace)?;
    wslice(&mut w, &state.post_trace)?;
    wslice(&mut w, &state.elig)?;
    wslice(&mut w, &state.syn_res)?;
    wslice(&mut w, &state.plastic_mask)?;
    wu32(&mut w, regions.len() as u32)?;
    for r in regions {
        wu32(&mut w, r.name.len() as u32)?;
        w.write_all(r.name.as_bytes())?;
        wu32(&mut w, r.range.start as u32)?;
        wu32(&mut w, r.range.end as u32)?;
    }
    // v5 trailer: receptor-based synapses
    wu32(&mut w, sc.receptor_mode as u32)?;
    wslice(&mut w, &state.i_slow)?;
    w.flush()
}

// ── bounds-checked reader over an in-memory byte buffer ──────────────────────
// Every read returns an `io::Error` (InvalidData) on a short or corrupt file
// instead of panicking. Reads are byte-wise, so nothing depends on alignment
// (the v5 trailer follows variable-length region names).
fn corrupt(what: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("corrupt snapshot: {what}"))
}

struct Cur<'a> {
    b: &'a [u8],
    p: usize,
}
impl<'a> Cur<'a> {
    fn take(&mut self, len: usize) -> io::Result<&'a [u8]> {
        let end = self
            .p
            .checked_add(len)
            .filter(|&end| end <= self.b.len())
            .ok_or_else(|| corrupt(format!("truncated at byte {} (need {len} more)", self.p)))?;
        let out = &self.b[self.p..end];
        self.p = end;
        Ok(out)
    }
    fn words(&mut self, n: usize, size: usize) -> io::Result<&'a [u8]> {
        let len = n.checked_mul(size).ok_or_else(|| corrupt("length overflow"))?;
        self.take(len)
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> io::Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn vec_u32(&mut self, n: usize) -> io::Result<Vec<u32>> {
        let b = self.words(n, 4)?;
        Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    fn vec_f32(&mut self, n: usize) -> io::Result<Vec<f32>> {
        let b = self.words(n, 4)?;
        Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    fn vec_pos(&mut self, n: usize) -> io::Result<Vec<[f32; 3]>> {
        let f = self.vec_f32(n.checked_mul(3).ok_or_else(|| corrupt("length overflow"))?)?;
        Ok(f.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect())
    }
}

pub fn load(path: &str) -> io::Result<Snapshot> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)?.read_to_end(&mut bytes)?;
    parse(&bytes)
}

fn parse(bytes: &[u8]) -> io::Result<Snapshot> {
    let mut c = Cur { b: bytes, p: 0 };

    if c.u32()? != MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad snapshot magic"));
    }
    let ver = c.u32()?;
    if ver == 0 || ver > VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("snapshot version {ver}, this engine reads 1..={VERSION}"),
        ));
    }
    let n = c.u32()?;
    let e = c.u32()?;
    let seed = c.u64()?;

    let dt = c.f32()?;
    let syn_scale = c.f32()?;
    let tau_syn = c.f32()?;
    let tau_ou = c.f32()?;
    let bg_mu = c.f32()?;
    let bg_sigma = c.f32()?;
    let tau_pre = c.f32()?;
    let tau_post = c.f32()?;
    let tau_elig = c.f32()?;
    let a_plus = c.f32()?;
    let a_minus = c.f32()?;
    let lr = c.f32()?;
    let w_max = c.f32()?;
    let plastic = c.u32()? != 0;
    let (std_u, std_tau_rec) = if ver >= 2 { (c.f32()?, c.f32()?) } else { (0.0, 200.0) };
    // pre-v3 brains have no memory cells, so this value never touched them
    let tau_syn_slow = if ver >= 3 { c.f32()? } else { 120.0 };
    let scalars = BrainScalars {
        dt, syn_scale, tau_syn, tau_syn_slow, tau_ou, bg_mu, bg_sigma,
        plastic, tau_pre, tau_post, tau_elig, a_plus, a_minus, lr, w_max,
        std_u, std_tau_rec,
        receptor_mode: false, // set from the v5 trailer below
    };

    let nn = n as usize;
    let ee = e as usize;
    let type_id = c.vec_u32(nn)?;
    let positions = c.vec_pos(nn)?;
    let offsets = c.vec_u32(nn + 1)?;
    let pre_index = c.vec_u32(ee)?;
    let v = c.vec_f32(nn)?;
    let u = c.vec_f32(nn)?;
    let i_syn = c.vec_f32(nn)?;
    let i_bg = c.vec_f32(nn)?;
    let rng_state = c.vec_u32(nn)?;
    let spike = c.vec_u32(nn)?;
    let weight = c.vec_f32(ee)?;
    let pre_trace = c.vec_f32(nn)?;
    let post_trace = c.vec_f32(nn)?;
    let elig = c.vec_f32(ee)?;
    let syn_res = if ver >= 2 { c.vec_f32(nn)? } else { vec![1.0f32; nn] };
    let plastic_mask = if ver >= 4 { c.vec_f32(ee)? } else { vec![1.0f32; ee] };
    let mut regions = Vec::new();
    if ver >= 4 {
        for _ in 0..c.u32()? {
            let len = c.u32()? as usize;
            let name = String::from_utf8_lossy(c.take(len)?).into_owned();
            let (lo, hi) = (c.u32()? as usize, c.u32()? as usize);
            regions.push(Region { name, range: lo..hi });
        }
    }
    let mut scalars = scalars;
    let i_slow = if ver >= 5 {
        scalars.receptor_mode = c.u32()? != 0;
        c.vec_f32(nn)?
    } else {
        vec![0.0f32; nn]
    };
    if c.p != bytes.len() {
        return Err(corrupt(format!("{} unexpected trailing bytes", bytes.len() - c.p)));
    }

    // Structural checks, so a damaged-but-full-length file is an error here
    // rather than a panic or an out-of-bounds GPU read later.
    if let Some(&t) = type_id.iter().find(|&&t| t > crate::brain::T_FS_MEM) {
        return Err(corrupt(format!("unknown neuron type {t}")));
    }
    if offsets[0] != 0
        || offsets.windows(2).any(|w| w[0] > w[1])
        || offsets[nn] as usize > ee
    {
        return Err(corrupt("synapse offsets are not a valid CSC index"));
    }
    if pre_index.iter().any(|&p| p as usize >= nn.max(1)) {
        return Err(corrupt("presynaptic index out of range"));
    }
    if regions.iter().any(|r| r.range.start > r.range.end || r.range.end > nn) {
        return Err(corrupt("region range out of bounds"));
    }

    let state = BrainState {
        v, u, i_syn, i_slow, i_bg, rng_state, spike, weight, pre_trace, post_trace, elig,
        syn_res, plastic_mask,
    };
    Ok(Snapshot { n, seed, scalars, type_id, positions, offsets, pre_index, state, regions })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> (u32, BrainScalars, Vec<u32>, Vec<[f32; 3]>, Connectivity, BrainState) {
        let n = 4u32;
        let mut sc = BrainScalars::quiet(1.0);
        sc.std_u = 0.3;
        sc.std_tau_rec = 250.0;
        sc.tau_syn_slow = 90.0;
        let type_id = vec![0u32, 1, 0, 1];
        let positions = vec![[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0], [9.0, 10.0, 11.0]];
        let conn = Connectivity {
            offsets: vec![0, 1, 2, 3, 3],
            pre_index: vec![0, 1, 2],
            weight: vec![0.5, -1.5, 2.25],
        };
        let state = BrainState {
            v: vec![-65.0, -64.0, -63.0, -62.0],
            u: vec![-13.0, -12.5, -12.0, -11.5],
            i_syn: vec![0.1, 0.2, 0.3, 0.4],
            i_slow: vec![0.0; 4],
            i_bg: vec![1.0, 1.1, 1.2, 1.3],
            rng_state: vec![7, 8, 9, 10],
            spike: vec![0, 1, 0, 1],
            weight: vec![0.5, -1.5, 2.25],
            pre_trace: vec![0.01, 0.02, 0.03, 0.04],
            post_trace: vec![0.05, 0.06, 0.07, 0.08],
            elig: vec![0.9, -0.8, 0.7],
            syn_res: vec![1.0, 0.7, 0.45, 1.0],
            plastic_mask: vec![1.0, 0.0, 0.3],
        };
        (n, sc, type_id, positions, conn, state)
    }

    #[test]
    fn short_term_depression_state_round_trips() {
        let (n, sc, type_id, positions, conn, state) = sample();
        let path = std::env::temp_dir().join("caine_snap_std.bin");
        let path = path.to_string_lossy().to_string();
        let regions = vec![
            Region { name: "eye".into(), range: 0..2 },
            Region { name: "memory".into(), range: 2..4 },
        ];
        save(&path, n, 1, &sc, &type_id, &positions, &conn, &state, &regions).unwrap();
        let s = load(&path).unwrap();
        assert_eq!(s.regions, regions);
        assert_eq!(s.state.plastic_mask, vec![1.0, 0.0, 0.3], "frozen wiring stays frozen");
        assert_eq!(s.scalars.std_u, 0.3);
        assert_eq!(s.scalars.std_tau_rec, 250.0);
        assert_eq!(s.scalars.tau_syn_slow, 90.0);
        assert_eq!(s.state.syn_res, state.syn_res);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn version_1_snapshots_still_load() {
        // Rewrite a v2 file into the exact v1 layout (no STD fields, no
        // resources) — what every brain saved before STD existed looks like.
        let (n, sc, type_id, positions, conn, state) = sample();
        let path = std::env::temp_dir().join("caine_snap_v1.bin");
        let path = path.to_string_lossy().to_string();
        save(&path, n, 9, &sc, &type_id, &positions, &conn, &state, &[]).unwrap();
        let v2 = std::fs::read(&path).unwrap();
        // v5 tail: receptor flag + i_slow (one f32 per neuron)
        let v2 = &v2[..v2.len() - 4 - n as usize * 4];
        // v4 tail: mask (one f32 per synapse) + empty region table (count 0)
        let v2 = &v2[..v2.len() - conn.synapses() * 4 - 4];
        let header = 4 + 4 + 4 + 4 + 8; // magic, version, n, e, seed
        let std_at = header + 13 * 4 + 4; // 13 f32 scalars + plastic flag
        let mut v1 = Vec::new();
        v1.extend_from_slice(&v2[..4]);
        v1.extend_from_slice(&1u32.to_le_bytes());
        v1.extend_from_slice(&v2[8..std_at]);
        // drop std_u, std_tau_rec, tau_syn_slow (v2/v3 fields) and the resources
        // (and, above, the v4 mask + regions)
        v1.extend_from_slice(&v2[std_at + 12..v2.len() - n as usize * 4]);
        std::fs::write(&path, &v1).unwrap();

        let s = load(&path).unwrap();
        assert_eq!(s.seed, 9);
        assert_eq!(s.scalars.std_u, 0.0, "v1 brains ran without STD");
        assert!(s.state.syn_res.iter().all(|&x| x == 1.0), "v1 resources load full");
        assert!(s.state.plastic_mask.iter().all(|&x| x == 1.0), "pre-v4 brains learn everywhere");
        assert!(s.regions.is_empty());
        assert_eq!(s.state.weight, state.weight);
        assert_eq!(s.state.elig, state.elig);
        assert_eq!(s.state.v, state.v);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn round_trip_is_exact() {
        let n = 4u32;
        let sc = BrainScalars::quiet(1.0);
        let type_id = vec![0u32, 1, 0, 1];
        let positions = vec![[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0], [9.0, 10.0, 11.0]];
        let conn = Connectivity {
            offsets: vec![0, 1, 2, 3, 3],
            pre_index: vec![0, 1, 2],
            weight: vec![0.5, -1.5, 2.25],
        };
        let state = BrainState {
            v: vec![-65.0, -64.0, -63.0, -62.0],
            u: vec![-13.0, -12.5, -12.0, -11.5],
            i_syn: vec![0.1, 0.2, 0.3, 0.4],
            i_slow: vec![0.0; 4],
            i_bg: vec![1.0, 1.1, 1.2, 1.3],
            rng_state: vec![7, 8, 9, 10],
            spike: vec![0, 1, 0, 1],
            weight: vec![0.5, -1.5, 2.25],
            pre_trace: vec![0.01, 0.02, 0.03, 0.04],
            post_trace: vec![0.05, 0.06, 0.07, 0.08],
            elig: vec![0.9, -0.8, 0.7],
            syn_res: vec![1.0; 4],
            plastic_mask: vec![1.0; 3],
        };

        let path = std::env::temp_dir().join("caine_snap_unittest.bin");
        let path = path.to_string_lossy().to_string();
        save(&path, n, 0xABCD, &sc, &type_id, &positions, &conn, &state, &[]).unwrap();
        let s = load(&path).unwrap();

        assert_eq!(s.n, n);
        assert_eq!(s.seed, 0xABCD);
        assert_eq!(s.type_id, type_id);
        assert_eq!(s.positions, positions);
        assert_eq!(s.offsets, conn.offsets);
        assert_eq!(s.pre_index, conn.pre_index);
        assert_eq!(s.state.v, state.v);
        assert_eq!(s.state.u, state.u);
        assert_eq!(s.state.i_syn, state.i_syn);
        assert_eq!(s.state.i_bg, state.i_bg);
        assert_eq!(s.state.rng_state, state.rng_state);
        assert_eq!(s.state.spike, state.spike);
        assert_eq!(s.state.weight, state.weight);
        assert_eq!(s.state.pre_trace, state.pre_trace);
        assert_eq!(s.state.post_trace, state.post_trace);
        assert_eq!(s.state.elig, state.elig);
        assert_eq!(s.scalars.dt, sc.dt);
        assert_eq!(s.scalars.plastic, sc.plastic);
        assert_eq!(s.scalars.w_max, sc.w_max);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn receptor_mode_and_slow_current_round_trip() {
        let (n, mut sc, type_id, positions, conn, mut state) = sample();
        sc.receptor_mode = true;
        state.i_slow = vec![0.5, -0.25, 3.0, 0.125];
        let path = std::env::temp_dir().join("caine_snap_receptor.bin");
        let path = path.to_string_lossy().to_string();
        let regions = vec![Region { name: "memory".into(), range: 0..4 }];
        save(&path, n, 3, &sc, &type_id, &positions, &conn, &state, &regions).unwrap();
        let s = load(&path).unwrap();
        assert!(s.scalars.receptor_mode, "the mode comes back from the file");
        assert_eq!(s.state.i_slow, state.i_slow);
        assert_eq!(s.state.i_syn, state.i_syn);
        assert_eq!(s.regions, regions);
        let _ = std::fs::remove_file(&path);

        // and an off-mode brain stays off
        sc.receptor_mode = false;
        save(&path, n, 3, &sc, &type_id, &positions, &conn, &state, &[]).unwrap();
        assert!(!load(&path).unwrap().scalars.receptor_mode);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn version_4_snapshots_load_with_receptors_off() {
        let (n, mut sc, type_id, positions, conn, mut state) = sample();
        sc.receptor_mode = true;
        state.i_slow = vec![9.0; 4];
        let path = std::env::temp_dir().join("caine_snap_v4.bin");
        let path = path.to_string_lossy().to_string();
        save(&path, n, 5, &sc, &type_id, &positions, &conn, &state, &[]).unwrap();
        let v5 = std::fs::read(&path).unwrap();
        // a v4 file is a v5 file without the trailer, with version 4
        let mut v4 = v5[..v5.len() - 4 - n as usize * 4].to_vec();
        v4[4..8].copy_from_slice(&4u32.to_le_bytes());
        std::fs::write(&path, &v4).unwrap();
        let s = load(&path).unwrap();
        assert!(!s.scalars.receptor_mode, "pre-v5 brains ran the legacy synapses");
        assert!(s.state.i_slow.iter().all(|&x| x == 0.0), "pre-v5 slow current loads as 0");
        assert_eq!(s.state.i_syn, state.i_syn);
        assert_eq!(s.state.plastic_mask, state.plastic_mask);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn truncated_or_corrupt_files_are_errors_not_panics() {
        let (n, sc, type_id, positions, conn, state) = sample();
        let path = std::env::temp_dir().join("caine_snap_trunc.bin");
        let path = path.to_string_lossy().to_string();
        let regions = vec![Region { name: "eye".into(), range: 0..2 }];
        save(&path, n, 1, &sc, &type_id, &positions, &conn, &state, &regions).unwrap();
        let full = std::fs::read(&path).unwrap();
        // every possible truncation point — what a kill mid-write leaves behind
        for cut in 0..full.len() {
            assert!(parse(&full[..cut]).is_err(), "a file cut at byte {cut} must not load");
        }
        assert!(parse(&full).is_ok());
        // trailing garbage
        let mut long = full.clone();
        long.push(0);
        assert!(parse(&long).is_err());
        // full length, damaged contents: an offset beyond the synapse count
        let header = 4 + 4 + 4 + 4 + 8 + 13 * 4 + 4 + 12; // through tau_syn_slow
        let offsets_at = header + n as usize * 4 + n as usize * 12;
        let mut bad = full.clone();
        bad[offsets_at + 4..offsets_at + 8].copy_from_slice(&99u32.to_le_bytes());
        assert!(parse(&bad).is_err());
        // a region that runs past the brain
        let mut bad = full.clone();
        let at = full.len() - 4 - n as usize * 4 - 4; // regions[0].range.end
        bad[at..at + 4].copy_from_slice(&(n + 1).to_le_bytes());
        assert!(parse(&bad).is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn save_is_atomic_and_keeps_a_backup() {
        let (n, mut sc, type_id, positions, conn, state) = sample();
        let dir = std::env::temp_dir().join(format!("caine_snap_atomic_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mind.bin").to_string_lossy().to_string();
        let (tmp, bak) = (format!("{path}.tmp"), format!("{path}.bak"));

        save(&path, n, 1, &sc, &type_id, &positions, &conn, &state, &[]).unwrap();
        assert!(!std::path::Path::new(&tmp).exists(), "no .tmp left behind");
        assert!(!std::path::Path::new(&bak).exists(), "nothing to back up on the first save");

        sc.std_u = 0.1; // a second, different save
        save(&path, n, 2, &sc, &type_id, &positions, &conn, &state, &[]).unwrap();
        assert!(!std::path::Path::new(&tmp).exists(), "no .tmp left behind");
        assert_eq!(load(&path).unwrap().seed, 2, "the new snapshot is in place");
        assert_eq!(load(&bak).unwrap().seed, 1, "the previous one is kept as .bak");

        // a save that cannot complete leaves the current file untouched
        std::fs::create_dir_all(&tmp).unwrap(); // a directory where .tmp would go
        assert!(save(&path, n, 3, &sc, &type_id, &positions, &conn, &state, &[]).is_err());
        assert_eq!(load(&path).unwrap().seed, 2, "a failed save leaves the old snapshot intact");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_bad_magic() {
        let path = std::env::temp_dir().join("caine_snap_badmagic.bin");
        std::fs::write(&path, [0u8; 64]).unwrap();
        assert!(load(path.to_string_lossy().as_ref()).is_err());
        let _ = std::fs::remove_file(&path);
    }
}
