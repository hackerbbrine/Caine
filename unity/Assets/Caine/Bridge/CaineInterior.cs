// Caine's interior: how his body is. Energy runs down just by living and comes
// back when he eats; pain jumps when he is hurt and fades; a sudden hurt is a
// startle. Unity owns the body; the engine gets it as interoception over the
// bridge (v5 interior block) — numbers about his body, never labels.
//
// Hazards report their exposure here every frame (ReportHazard), drain energy
// (Drain) and hurt (Hurt / Ache); food calls Eat.

using System;
using UnityEngine;

namespace Caine
{
    public class CaineInterior : MonoBehaviour
    {
        [Header("Energy")]
        [Range(0f, 1f)] public float energy = 0.8f;
        [Tooltip("Energy lost per second just by living (1/240: full to empty in 4 min).")]
        public float decayPerSecond = 1f / 240f;

        [Header("Pain")]
        [Tooltip("Pain fades with this time constant (s).")]
        public float painTau = 1f;
        [Tooltip("A hurt at least this big is a startle event.")]
        public float startleThreshold = 0.2f;
        [Tooltip("Minimum seconds between two startle events.")]
        public float startleRefractory = 0.5f;

        [Header("Feedback (for people watching, not for him)")]
        [Tooltip("Tinted toward grey as energy runs out (optional).")]
        public Renderer bodyRenderer;
        public bool showHud = true;
        [Tooltip("Log the body state to the console / Player.log every N s (0 = never).")]
        public float logEverySeconds = 5f;

        public float Pain { get; private set; }
        /// Hazard exposure this frame, [0,1] (the max any hazard reported).
        public float Hazard { get; private set; }
        public uint EatCount { get; private set; }
        public uint StartleCount { get; private set; }
        /// Bridge tick_counter when he last ate (0 = never).
        public uint LastEatTick { get; private set; }
        public float LastEatTime { get; private set; } = -1f;
        public float LastStartleTime { get; private set; } = -1000f;

        /// Fired once per meal with the nutrition gained.
        public event Action<float> Ate;
        /// Fired once per startle with the size of the hurt.
        public event Action<float> Startled;

        CaineBridge _b;
        float _retry, _hazardNext, _logLeft;
        Color _bodyColor;
        Material _bodyMat;

        void Start()
        {
            _b = new CaineBridge();
            _b.Open();
            if (bodyRenderer)
            {
                _bodyMat = bodyRenderer.material; // own instance
                _bodyColor = _bodyMat.color;
            }
            _logLeft = logEverySeconds;
        }

        // --- what the world does to him -------------------------------------

        /// He ate something worth `nutrition` energy.
        public void Eat(float nutrition)
        {
            energy = Mathf.Clamp01(energy + nutrition);
            EatCount++;
            LastEatTime = Time.time;
            if (_b != null && _b.IsOpen) _b.Poll();
            LastEatTick = Math.Max(1u, _b != null && _b.IsOpen ? _b.Tick : 0u);
            Ate?.Invoke(nutrition);
        }

        /// Lose energy (hazards, effort).
        public void Drain(float amount) => energy = Mathf.Clamp01(energy - Mathf.Max(0f, amount));

        /// A sudden hurt: pain jumps; a big enough one is a startle.
        public void Hurt(float amount)
        {
            if (amount <= 0f) return;
            Pain = Mathf.Clamp01(Pain + amount);
            if (amount >= startleThreshold && Time.time - LastStartleTime >= startleRefractory)
            {
                StartleCount++;
                LastStartleTime = Time.time;
                Startled?.Invoke(amount);
            }
        }

        /// A steady ache: pain is held at least at `level` (no startle).
        public void Ache(float level) => Pain = Mathf.Max(Pain, Mathf.Clamp01(level));

        /// A hazard says how exposed he is right now, [0,1] (call every frame).
        public void ReportHazard(float exposure) => _hazardNext = Mathf.Max(_hazardNext, Mathf.Clamp01(exposure));

        // --- the body over time ---------------------------------------------

        void Update()
        {
            float dt = Time.deltaTime;
            energy = Mathf.Clamp01(energy - decayPerSecond * dt);
            if (_bodyMat)
                _bodyMat.color = Color.Lerp(new Color(0.35f, 0.35f, 0.38f), _bodyColor, Mathf.Sqrt(energy));
        }

        void LateUpdate()
        {
            // hazards reported during Update; fade pain after them
            Hazard = _hazardNext;
            _hazardNext = 0f;
            Pain *= Mathf.Exp(-Time.deltaTime / Mathf.Max(0.01f, painTau));

            if (logEverySeconds > 0f && (_logLeft -= Time.deltaTime) <= 0f)
            {
                _logLeft = logEverySeconds;
                Debug.Log($"[Caine] body: energy {energy:0.00}  pain {Pain:0.00}  hazard {Hazard:0.00}  " +
                          $"meals {EatCount}  startles {StartleCount}");
            }

            if (!_b.IsOpen)
            {
                _retry -= Time.deltaTime;
                if (_retry <= 0f) { _retry = 1f; _b.Open(); }
                return;
            }
            _b.Poll();
            if (!_b.EngineAlive) { _b.Dispose(); _b = new CaineBridge(); return; }
            _b.WriteInterior(energy, Pain, LastEatTick, EatCount, StartleCount, Hazard);
        }

        void OnGUI()
        {
            if (!showHud) return;
            const float x = 8, y = 112, w = 330;
            GUI.Box(new Rect(x, y, w, 78), GUIContent.none);
            GUI.Label(new Rect(x + 8, y + 4, w, 22), "Caine's body (interoception)");
            Bar(new Rect(x + 8, y + 28, 200, 12), energy, new Color(0.3f, 0.9f, 0.4f));
            GUI.Label(new Rect(x + 214, y + 24, 120, 22), $"energy {energy:0.00}");
            Bar(new Rect(x + 8, y + 46, 200, 12), Pain, new Color(1f, 0.35f, 0.25f));
            GUI.Label(new Rect(x + 214, y + 42, 120, 22), $"pain {Pain:0.00}");
            string ate = LastEatTime < 0f ? "never ate" : $"ate {Time.time - LastEatTime:0}s ago";
            GUI.Label(new Rect(x + 8, y + 58, w, 22), $"{ate}  ·  meals {EatCount}  ·  startles {StartleCount}  ·  hazard {Hazard:0.00}");
        }

        static void Bar(Rect r, float v, Color c)
        {
            var prev = GUI.color;
            GUI.color = new Color(0f, 0f, 0f, 0.5f);
            GUI.DrawTexture(r, Texture2D.whiteTexture);
            GUI.color = c;
            GUI.DrawTexture(new Rect(r.x, r.y, r.width * Mathf.Clamp01(v), r.height), Texture2D.whiteTexture);
            GUI.color = prev;
        }

        void OnDisable() => _b?.Dispose();
    }
}
