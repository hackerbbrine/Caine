// Caine Engine ↔ Unity shared-memory bridge client (reader).
// Matches engine/src/bridge.rs protocol v2. File-backed mmap at
// %TEMP%/caine_bridge.shm. Newest-wins: always read the buffer named by
// write_buffer_index.
//
// v2 adds a Unity→engine sensory region after the two activity buffers; its
// byte offset and field sizes are in the header (O_SENS_OFF 0x28, sense_vec
// 0x2C, audio 0x30, eye_w 0x34, eye_h 0x38). To feed real senses, write the
// region (sense_vec floats, audio samples, eye_l, eye_r) and set its leading
// u32 to 1; the engine consumes and clears it each tick. Activity-read path is
// unchanged from v1. (Senses writer not yet implemented here.)
//
// v3 adds an engine→Unity motor region (offset at header O_MOTOR_OFF 0x3C):
// u32 motor_tick, then f32 activation[6] and u32 pressed[6] for the 6 controls
// (forward, back, left, right, up, down). The character controller reads these
// to move Caine. (Motor reader not yet implemented here.)
//
// NOTE: written against the verified protocol but not yet run inside Unity
// (Unity not installed in the dev environment). Verify on first Unity launch.

using System;
using System.IO;
using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;
using UnityEngine;

namespace Caine
{
    [StructLayout(LayoutKind.Sequential)]
    public struct ActivityRecord
    {
        public Vector3 pos;  // 12 bytes
        public float v;      // 4
        public uint spike;   // 4  => 20 bytes, matches REC_SIZE
    }

    public sealed class CaineBridge : IDisposable
    {
        const int HEADER = 128, CONTROL = 64, REC = 20;
        const uint MAGIC = 0x4341494E; // "CAIN"

        // header offsets
        const long O_TICK = 0x08, O_FLAGS = 0x0C, O_NCOUNT = 0x10,
                   O_WBUF = 0x18, O_SIMT = 0x20, O_COMMAND = 0x80;

        // commands
        public const uint CMD_NONE = 0, CMD_PAUSE = 1, CMD_RESUME = 2, CMD_RESET = 3;

        MemoryMappedFile _mmf;
        MemoryMappedViewAccessor _acc;
        long _act0, _act1;

        public int NeuronCount { get; private set; }
        public uint Tick { get; private set; }
        public float SimTimeMs { get; private set; }
        public bool EngineAlive { get; private set; }
        public bool IsOpen => _acc != null;

        public bool Open()
        {
            string path = Path.Combine(Path.GetTempPath(), "caine_bridge.shm");
            if (!File.Exists(path)) return false;
            try
            {
                var fs = File.Open(path, FileMode.Open, FileAccess.ReadWrite, FileShare.ReadWrite);
                _mmf = MemoryMappedFile.CreateFromFile(fs, null, 0,
                    MemoryMappedFileAccess.ReadWrite, HandleInheritability.None, false);
                _acc = _mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.ReadWrite);
            }
            catch (Exception e) { Debug.LogWarning($"[Caine] bridge open failed: {e.Message}"); Close(); return false; }

            if (_acc.ReadUInt32(0x00) != MAGIC) { Debug.LogWarning("[Caine] bad magic"); Close(); return false; }

            NeuronCount = (int)_acc.ReadUInt32(O_NCOUNT);
            _act0 = HEADER + CONTROL;
            _act1 = _act0 + (long)NeuronCount * REC;
            Debug.Log($"[Caine] bridge open: {NeuronCount} neurons");
            return true;
        }

        /// Read the fresh frame into dest (length must be >= NeuronCount).
        /// Returns true if this is a newer tick than last read.
        public bool ReadFrame(ActivityRecord[] dest)
        {
            if (_acc == null) return false;
            EngineAlive = (_acc.ReadUInt32(O_FLAGS) & 1) != 0;
            uint tick = _acc.ReadUInt32(O_TICK);
            SimTimeMs = _acc.ReadSingle(O_SIMT);
            long baseOff = _acc.ReadUInt32(O_WBUF) == 0 ? _act0 : _act1;
            _acc.ReadArray(baseOff, dest, 0, NeuronCount);
            bool isNew = tick != Tick;
            Tick = tick;
            return isNew;
        }

        public void SendCommand(uint cmd) => _acc?.Write(O_COMMAND, cmd);

        public void Close()
        {
            _acc?.Dispose(); _mmf?.Dispose();
            _acc = null; _mmf = null;
        }

        public void Dispose() => Close();
    }
}
