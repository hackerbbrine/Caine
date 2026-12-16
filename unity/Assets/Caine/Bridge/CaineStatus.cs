// Periodic bridge status to the log, so a headless/player run can be verified
// from Player.log without a display.

using System.Text;
using UnityEngine;

namespace Caine
{
    public class CaineStatus : MonoBehaviour
    {
        public float period = 1f;

        static readonly string[] Names = { "fwd", "back", "left", "right", "up", "down" };
        CaineBridge _b;
        readonly float[] _act = new float[CaineBridge.CONTROLS];
        readonly uint[] _pressed = new uint[CaineBridge.CONTROLS];
        float _t;

        void Start()
        {
            _b = new CaineBridge();
            _b.Open();
        }

        void Update()
        {
            _t -= Time.deltaTime;
            if (_t > 0f) return;
            _t = period;

            if (!_b.IsOpen)
            {
                Debug.Log("[Caine] status: engine bridge not found yet (is the engine running?)");
                _b.Open();
                return;
            }
            _b.Poll();
            _b.ReadMotor(_act, _pressed);
            var sb = new StringBuilder();
            for (int i = 0; i < CaineBridge.CONTROLS; i++)
                if (_pressed[i] != 0) sb.Append(Names[i]).Append(' ');
            string held = sb.Length == 0 ? "—" : sb.ToString().TrimEnd();
            _b.ReadMind(out bool fix, out int mem, out int dirs, out float dop);
            Debug.Log($"[Caine] status: tick {_b.Tick}  sim {_b.SimTimeMs:F0}ms  " +
                      $"alive {_b.EngineAlive}  motorTick {_b.MotorTick}  held: {held}  " +
                      $"mind: fixating {fix} memory {(mem < 0 ? "-" : mem + "/" + dirs)} dopamine {dop:+0.00;-0.00;0.00}");
        }

        void OnDisable() => _b?.Dispose();
    }
}
