// Caine Engine ↔ Unity shared-memory bridge client (protocol v5).
// File-backed mmap at %TEMP%/caine_bridge.shm. See docs/UNITY_INTEGRATION.md.
//   - activity (engine→Unity): double-buffered, newest-wins by write_buffer_index
//   - sensory region (Unity→engine): write senses, set valid=1; sense_seq
//     (0x94) is odd while writing so the engine can drop a torn frame
//   - heartbeat (0x1C, engine→Unity): a frozen non-zero one = engine killed
//   - teacher block (Unity→engine, v4): where the target really is (tutor only);
//                                       valid=1 per write, engine reads & clears
//   - motor region  (engine→Unity): motor_tick, activation[6], pressed[6],
//                                   gaze[4], gaze_tick (v4)
//   - interior region (Unity→engine, v5): interoception — energy, pain,
//                                   last-eat tick (appended after motor)

using System;
using System.IO;
using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;
using System.Threading;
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
        public const int CONTROLS = 6; // forward, back, left, right, up, down
        public const int GAZE = 4;     // left, right, up, down (eye/head turns)
        const int HEADER = 128, CONTROL = 64, REC = 20;
        const uint MAGIC = 0x4341494E; // "CAIN"

        // header offsets
        const long O_TICK = 0x08, O_FLAGS = 0x0C, O_NCOUNT = 0x10,
                   O_WBUF = 0x18, O_SIMT = 0x20,
                   O_SENS_OFF = 0x28, O_SENS_VEC = 0x2C, O_SENS_AUD = 0x30,
                   O_SENS_EW = 0x34, O_SENS_EH = 0x38, O_MOTOR_OFF = 0x3C,
                   O_COMMAND = 0x80, O_PROTO = 0x04,
                   O_TEACH_VALID = 0x84, O_TEACH_TX = 0x88, O_TEACH_TY = 0x8C, O_TEACH_VIS = 0x90,
                   O_HEARTBEAT = 0x1C, O_SENSE_SEQ = 0x94;
        const long O_INTERIOR_OFF = 0x40; // v5: interior_region_offset (0 = none)
        public const int INTERIOR_BYTES = 32;

        // Engine heartbeat (0x1C): engines that keep one (--mind) bump it every
        // loop. If it stops changing while the alive flag is still set, the
        // engine was killed without clearing the flag. Shared by every bridge
        // instance (they all map the same file), so a reopen of a dead file is
        // recognised at once instead of after another timeout.
        const float HeartbeatTimeout = 3f; // seconds (an autosave takes well under 1 s)
        static uint s_heartbeat;
        static float s_heartbeatSeen = -1f;

        public const uint CMD_NONE = 0, CMD_PAUSE = 1, CMD_RESUME = 2, CMD_RESET = 3, CMD_QUIT = 4;

        MemoryMappedFile _mmf;
        MemoryMappedViewAccessor _acc;
        long _act0, _act1, _sensOff, _motorOff;
        long _interiorOff; // v5; 0 = the engine has no interior region

        public int NeuronCount { get; private set; }
        public int SenseVecN { get; private set; }
        public int AudioSamples { get; private set; }
        public int EyeW { get; private set; }
        public int EyeH { get; private set; }
        public uint Tick { get; private set; }
        public uint MotorTick { get; private set; }
        public uint GazeTick { get; private set; }
        public uint Protocol { get; private set; }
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

            Protocol = _acc.ReadUInt32(O_PROTO);
            EngineAlive = ReadAlive();
            NeuronCount = (int)_acc.ReadUInt32(O_NCOUNT);
            SenseVecN = (int)_acc.ReadUInt32(O_SENS_VEC);
            AudioSamples = (int)_acc.ReadUInt32(O_SENS_AUD);
            EyeW = (int)_acc.ReadUInt32(O_SENS_EW);
            EyeH = (int)_acc.ReadUInt32(O_SENS_EH);
            _act0 = HEADER + CONTROL;
            _act1 = _act0 + (long)NeuronCount * REC;
            _sensOff = _acc.ReadUInt32(O_SENS_OFF);
            _motorOff = _acc.ReadUInt32(O_MOTOR_OFF);
            GazeTick = _acc.ReadUInt32(_motorOff + 4 + 8L * CONTROLS + 4L * GAZE);
            _interiorOff = Protocol >= 5 ? _acc.ReadUInt32(O_INTERIOR_OFF) : 0;
            if (_interiorOff + INTERIOR_BYTES > _acc.Capacity) _interiorOff = 0;
            Debug.Log($"[Caine] bridge open (protocol v{Protocol}): {NeuronCount} neurons, eyes {EyeW}x{EyeH}, " +
                      $"audio {AudioSamples}, sense_vec {SenseVecN}");
            return true;
        }

        /// Read the fresh activity frame into dest (length >= NeuronCount).
        public bool ReadFrame(ActivityRecord[] dest)
        {
            if (_acc == null) return false;
            EngineAlive = ReadAlive();
            uint tick = _acc.ReadUInt32(O_TICK);
            SimTimeMs = _acc.ReadSingle(O_SIMT);
            long baseOff = _acc.ReadUInt32(O_WBUF) == 0 ? _act0 : _act1;
            _acc.ReadArray(baseOff, dest, 0, NeuronCount);
            bool isNew = tick != Tick;
            Tick = tick;
            return isNew;
        }

        /// Cheaply refresh Tick / SimTimeMs / EngineAlive from the header without
        /// reading the whole activity frame. Returns false if the bridge is closed.
        public bool Poll()
        {
            if (_acc == null) return false;
            EngineAlive = ReadAlive();
            Tick = _acc.ReadUInt32(O_TICK);
            SimTimeMs = _acc.ReadSingle(O_SIMT);
            return true;
        }

        // The alive flag, unless the engine's heartbeat has frozen (killed with
        // the flag still set). Engines that keep no heartbeat (0): the flag alone.
        bool ReadAlive()
        {
            if ((_acc.ReadUInt32(O_FLAGS) & 1) == 0) return false;
            uint hb = _acc.ReadUInt32(O_HEARTBEAT);
            if (hb == 0) return true;
            float now = Time.realtimeSinceStartup;
            if (hb != s_heartbeat || s_heartbeatSeen < 0f) { s_heartbeat = hb; s_heartbeatSeen = now; }
            return now - s_heartbeatSeen < HeartbeatTimeout;
        }

        /// Write Caine's senses to the engine. Arrays may be null to skip a field;
        /// non-null arrays must match the header sizes. Sets valid=1 last.
        /// sense_seq (0x94) is odd while writing, so the engine can drop a
        /// frame it read half-overwritten.
        public void WriteSenses(float[] senseVec, float[] audio, float[] eyeL, float[] eyeR)
        {
            if (_acc == null) return;
            uint seq = _acc.ReadUInt32(O_SENSE_SEQ) & ~1u;
            _acc.Write(O_SENSE_SEQ, seq + 1); // odd: writing
            Thread.MemoryBarrier();
            long off = _sensOff + 4; // skip valid
            if (senseVec != null && SenseVecN > 0) _acc.WriteArray(off, senseVec, 0, SenseVecN);
            off += 4L * SenseVecN;
            if (audio != null && AudioSamples > 0) _acc.WriteArray(off, audio, 0, AudioSamples);
            off += 4L * AudioSamples;
            int eye = EyeW * EyeH;
            if (eyeL != null && eye > 0) _acc.WriteArray(off, eyeL, 0, eye);
            off += 4L * eye;
            if (eyeR != null && eye > 0) _acc.WriteArray(off, eyeR, 0, eye);
            Thread.MemoryBarrier();
            _acc.Write(O_SENSE_SEQ, seq + 2); // even: complete
            _acc.Write(_sensOff, (uint)1); // mark fresh (engine consumes & clears)
        }

        /// Read the decoded motor state. activation/pressed must be length 6.
        /// Returns true if a newer motor frame than last read.
        public bool ReadMotor(float[] activation, uint[] pressed)
        {
            if (_acc == null) return false;
            uint mt = _acc.ReadUInt32(_motorOff);
            long a = _motorOff + 4;
            _acc.ReadArray(a, activation, 0, CONTROLS);
            _acc.ReadArray(a + 4L * CONTROLS, pressed, 0, CONTROLS);
            bool isNew = mt != MotorTick;
            MotorTick = mt;
            return isNew;
        }

        /// Read the latest gaze decision (gaze must be length 4: left, right,
        /// up, down). Returns true once per new decision (protocol v4).
        public bool ReadGaze(float[] gaze)
        {
            if (_acc == null || Protocol < 4) return false;
            long g = _motorOff + 4 + 8L * CONTROLS;
            uint tick = _acc.ReadUInt32(g + 4L * GAZE);
            if (tick == GazeTick) return false;
            // The engine writes the decision, then bumps the tick. If it
            // published again while we read, read again: otherwise the newer
            // decision would be kept under the older tick and applied twice.
            for (int tries = 0; tries < 3; tries++)
            {
                _acc.ReadArray(g, gaze, 0, GAZE);
                uint after = _acc.ReadUInt32(g + 4L * GAZE);
                if (after == tick) break;
                tick = after;
            }
            GazeTick = tick;
            return true;
        }

        /// What the brain is doing (v4 mind block): fixation cells firing, the
        /// direction the memory map holds (-1 = none; 0 = right, counter-
        /// clockwise, `dirs` directions), and the last dopamine.
        public bool ReadMind(out bool fixating, out int memoryDir, out int dirs, out float dopamine)
        {
            fixating = false; memoryDir = -1; dirs = 0; dopamine = 0f;
            if (_acc == null || Protocol < 4) return false;
            long m = _motorOff + 4 + 8L * CONTROLS + 4L * GAZE + 4;
            fixating = _acc.ReadUInt32(m) != 0;
            memoryDir = _acc.ReadInt32(m + 4);
            dirs = (int)_acc.ReadUInt32(m + 8);
            dopamine = _acc.ReadSingle(m + 12);
            return true;
        }

        /// Tell the engine's tutor where the target really is: its offset from
        /// the centre of gaze in [-1,1] field-of-view units (+x right, +y up),
        /// and whether Caine could see it. Never shown to the brain itself.
        public void WriteTeacher(float tx, float ty, bool visible)
        {
            if (_acc == null || Protocol < 4) return;
            _acc.Write(O_TEACH_TX, tx);
            _acc.Write(O_TEACH_TY, ty);
            _acc.Write(O_TEACH_VIS, visible ? 1f : 0f);
            _acc.Write(O_TEACH_VALID, (uint)1);
        }

        /// Withdraw the tutor's reading (call when the teacher stops writing),
        /// so the engine never acts on a stale one. The engine also clears it
        /// each time it reads.
        public void ClearTeacher()
        {
            if (_acc == null || Protocol < 4) return;
            _acc.Write(O_TEACH_VALID, (uint)0);
        }

        /// True when the engine has an interior (interoception) region (v5).
        public bool HasInterior => _acc != null && _interiorOff > 0;

        /// Tell the engine how Caine's body is (v5 interior block): energy and
        /// pain in [0,1], the bridge tick of his last meal (0 = never), meal and
        /// startle counters (bumped once per event), and hazard exposure [0,1].
        public void WriteInterior(float energy, float pain, uint lastEatTick,
                                  uint eatCount, uint startleCount, float hazard)
        {
            if (!HasInterior) return;
            long o = _interiorOff;
            _acc.Write(o + 4, energy);
            _acc.Write(o + 8, pain);
            _acc.Write(o + 12, lastEatTick);
            _acc.Write(o + 16, eatCount);
            _acc.Write(o + 20, startleCount);
            _acc.Write(o + 24, hazard);
            _acc.Write(o, (uint)1); // valid last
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
