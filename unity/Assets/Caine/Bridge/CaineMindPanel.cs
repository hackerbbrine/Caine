// The mind dashboard: what Caine's brain is doing right now, read from his
// neurons over the bridge (v4 mind block) — never animated, never guessed.
//   - an on-screen panel: fixating / remembering a direction / last move /
//     dopamine;
//   - in the world, a thin line from his head toward the direction his memory
//     map holds (only while it holds one) — "where he thinks it is".

using UnityEngine;

namespace Caine
{
    public class CaineMindPanel : MonoBehaviour
    {
        [Tooltip("Caine's reference eye (for the memory line's orientation).")]
        public Camera eye;
        public float lineLength = 2.5f;

        CaineBridge _b;
        LineRenderer _line;
        readonly float[] _gaze = new float[CaineBridge.GAZE];
        string _lastMove = "—";
        bool _fix;
        int _mem = -1, _dirs = 12;
        float _dop, _retry;

        void Start()
        {
            _b = new CaineBridge();
            _b.Open();
            var go = new GameObject("MemoryLine");
            _line = go.AddComponent<LineRenderer>();
            _line.positionCount = 2;
            _line.startWidth = 0.05f;
            _line.endWidth = 0.01f;
            _line.material = new Material(Shader.Find("Sprites/Default"));
            _line.startColor = new Color(1f, 0.85f, 0.2f, 0.9f);
            _line.endColor = new Color(1f, 0.85f, 0.2f, 0.1f);
            _line.enabled = false;
        }

        void Update()
        {
            if (!_b.IsOpen)
            {
                _retry -= Time.deltaTime;
                if (_retry <= 0f) { _retry = 1f; _b.Open(); }
                _line.enabled = false;
                return;
            }
            _b.Poll();
            if (!_b.EngineAlive) { _b.Dispose(); _b = new CaineBridge(); _line.enabled = false; return; }
            _b.ReadMind(out _fix, out _mem, out _dirs, out _dop);
            if (_b.ReadGaze(_gaze)) _lastMove = MoveName(_gaze);

            var head = eye ? eye.transform : transform;
            if (_mem >= 0 && _dirs > 0)
            {
                float a = _mem * 2f * Mathf.PI / _dirs; // 0 = right, counter-clockwise
                Vector3 dir = (head.forward + 0.8f * (Mathf.Cos(a) * head.right + Mathf.Sin(a) * head.up)).normalized;
                _line.SetPosition(0, head.position);
                _line.SetPosition(1, head.position + dir * lineLength);
                _line.enabled = true;
            }
            else _line.enabled = false;
        }

        static string MoveName(float[] g)
        {
            string h = g[0] > 0.5f ? "left" : g[1] > 0.5f ? "right" : "";
            string v = g[2] > 0.5f ? "up" : g[3] > 0.5f ? "down" : "";
            string s = (h + " " + v).Trim();
            return s.Length == 0 ? "holds still" : s;
        }

        static readonly string[] Dir12 =
            { "right", "right-up", "up-right", "up", "up-left", "left-up",
              "left", "left-down", "down-left", "down", "down-right", "right-down" };

        void OnGUI()
        {
            if (!_b.IsOpen) { GUI.Label(new Rect(10, 10, 400, 24), "Caine: engine not running"); return; }
            string mem = _mem < 0 ? "nothing" : (_dirs == 12 ? Dir12[_mem] : $"direction {_mem}/{_dirs}");
            GUI.Box(new Rect(8, 8, 330, 98), GUIContent.none);
            GUI.Label(new Rect(16, 12, 320, 22), "Caine's mind (read from his neurons)");
            GUI.Label(new Rect(16, 34, 320, 22), _fix ? "fixation: ON — something is right in front of him" : "fixation: off");
            GUI.Label(new Rect(16, 54, 320, 22), $"remembers: {mem}");
            GUI.Label(new Rect(16, 74, 320, 22), $"last gaze move: {_lastMove}    dopamine {_dop:+0.00;-0.00;0.00}");
        }

        void OnDisable()
        {
            _b?.Dispose();
            if (_line) Destroy(_line.gameObject);
        }
    }
}
