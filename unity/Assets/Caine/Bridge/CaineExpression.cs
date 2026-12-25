// Caine's face, driven only by his neurons: the bridge's mind block
// (dopamine, fixation) and the activity frame. Never an animation that fakes
// a feeling: with no engine the face is neutral and still.
//   - the jaw opens with recent positive dopamine (smoothed over ~1 s);
//   - the eyes squint and tilt (inner corners down) with recent negative
//     dopamine;
//   - the eyes widen a touch while his fixation cells fire;
//   - a slow, regular blink whose rate follows how much of his brain is
//     spiking, relative to his own recent average (busier -> blinks more).
// The memory direction is not drawn here: CaineMindPanel shows it as a line.

using UnityEngine;

namespace Caine
{
    public class CaineExpression : MonoBehaviour
    {
        public Transform jaw, eyeL, eyeR;
        [Tooltip("The jaw's hinge (its back top edge), in Caine's local space.")]
        public Vector3 jawHinge = new Vector3(0f, -0.025f, -0.45f);
        public float maxJawDeg = 25f;
        [Tooltip("Smoothed dopamine that gives the full expression (the engine pays up to ±0.2 per move).")]
        public float dopamineFull = 0.08f;
        [Tooltip("Seconds over which dopamine is averaged.")]
        public float dopamineTau = 1.2f;
        [Tooltip("How fast the face settles back to neutral when the engine is gone (s).")]
        public float neutralTau = 0.3f;
        public float maxSquint = 0.55f, maxTiltDeg = 18f, fixationWiden = 0.15f;
        [Tooltip("Blinks per minute at his usual activity; scaled by activity / its slow average (x0.25..x4).")]
        public float blinksPerMinute = 10f;
        [Tooltip("Seconds between reads of the full activity frame.")]
        public float activityPeriod = 0.25f;

        const float BlinkTime = 0.24f;
        const float StaleAfter = 0.5f; // s without a new engine tick

        uint _lastTick;
        float _tickAge;

        CaineBridge _b;
        ActivityRecord[] _frame;
        float _retry, _readLeft;
        float _pos, _neg, _fix;              // smoothed drives
        float _act = -1f, _actRef = -1f;     // spiking fraction: ~1 s and ~30 s averages
        float _blinkPhase, _blinkT = -1f;
        Vector3 _jawPos, _eyeLScale, _eyeRScale;
        Quaternion _jawRot, _eyeLRot, _eyeRRot;
        bool _started;

        void Start()
        {
            // The jaw and eyes are moved and scaled by hand every frame. If their
            // colliders stay on them, Caine's Rigidbody gets a new compound shape
            // (mass centre, inertia) each frame and the opening jaw is swept into
            // whatever is near him. Keep a still copy of each at the rest pose for
            // physics instead, and animate only the visuals.
            FreezeCollider(jaw);
            FreezeCollider(eyeL);
            FreezeCollider(eyeR);
            if (jaw) { _jawPos = jaw.localPosition; _jawRot = jaw.localRotation; }
            if (eyeL) { _eyeLScale = eyeL.localScale; _eyeLRot = eyeL.localRotation; }
            if (eyeR) { _eyeRScale = eyeR.localScale; _eyeRRot = eyeR.localRotation; }
            _started = true;
            _b = new CaineBridge();
            _b.Open();
        }

        // Move part's box or sphere collider onto a still sibling at the same pose.
        void FreezeCollider(Transform part)
        {
            if (!part || !part.parent || !part.GetComponentInParent<Rigidbody>()) return;
            var col = part.GetComponent<Collider>();
            if (!col || !col.enabled || !(col is BoxCollider || col is SphereCollider)) return;
            var still = new GameObject(part.name + "_collider");
            still.layer = part.gameObject.layer;
            still.transform.SetParent(part.parent, false);
            still.transform.localPosition = part.localPosition;
            still.transform.localRotation = part.localRotation;
            still.transform.localScale = part.localScale;
            if (col is BoxCollider b)
            {
                var c = still.AddComponent<BoxCollider>();
                c.center = b.center; c.size = b.size;
            }
            else
            {
                var s = (SphereCollider)col;
                var c = still.AddComponent<SphereCollider>();
                c.center = s.center; c.radius = s.radius;
            }
            var copy = still.GetComponent<Collider>();
            copy.isTrigger = col.isTrigger;
            copy.sharedMaterial = col.sharedMaterial;
            col.enabled = false;
        }

        // Is a live engine on the other end? (Reopens the bridge at most 1/s.)
        bool Connected(float dt)
        {
            if (!_b.IsOpen)
            {
                _retry -= dt;
                if (_retry > 0f) return false;
                _retry = 1f;
                if (!_b.Open()) return false;
            }
            _b.Poll();
            if (_b.EngineAlive) return true;
            _b.Dispose();
            _b = new CaineBridge();
            _retry = 1f;
            _act = _actRef = -1f;
            _tickAge = 0f;
            return false;
        }

        void Update()
        {
            float dt = Time.deltaTime;
            bool live = Connected(dt);

            // The mind block is rewritten every engine cycle along with the
            // tick. If the tick stops (engine paused or stalled, or killed and
            // not yet noticed), the last dopamine would hold the face forever:
            // treat the block as stale and let the face settle.
            if (live)
            {
                if (_b.Tick != _lastTick) { _lastTick = _b.Tick; _tickAge = 0f; }
                else _tickAge += dt;
                live = _tickAge < StaleAfter;
            }

            float pos = 0f, neg = 0f, fix = 0f;
            if (live && _b.ReadMind(out bool fixating, out _, out _, out float dop))
            {
                pos = Mathf.Max(dop, 0f);
                neg = Mathf.Max(-dop, 0f);
                fix = fixating ? 1f : 0f;
            }
            float k = 1f - Mathf.Exp(-dt / (live ? dopamineTau : neutralTau));
            _pos += (pos - _pos) * k;
            _neg += (neg - _neg) * k;
            _fix += (fix - _fix) * (1f - Mathf.Exp(-dt / (live ? 0.15f : neutralTau)));

            if (live) ReadActivity(dt);

            // Blink: a regular rhythm whose rate is his activity relative to
            // his own norm. Only a live brain blinks; a blink under way when
            // the engine goes finishes, then the face stays still.
            if (_blinkT < 0f && live && _act >= 0f)
            {
                float ratio = Mathf.Clamp((_act + 1e-5f) / (_actRef + 1e-5f), 0.25f, 4f);
                _blinkPhase += dt * blinksPerMinute / 60f * ratio;
                if (_blinkPhase >= 1f) { _blinkPhase -= 1f; _blinkT = 0f; }
            }
            float closed = 0f;
            if (_blinkT >= 0f)
            {
                _blinkT += dt;
                if (_blinkT >= BlinkTime) _blinkT = -1f;
                else closed = Mathf.Sin(Mathf.PI * _blinkT / BlinkTime);
            }

            Apply(Mathf.Clamp01(_pos / dopamineFull), Mathf.Clamp01(_neg / dopamineFull),
                  Mathf.Clamp01(_fix), closed);
        }

        void ReadActivity(float dt)
        {
            _readLeft -= dt;
            if (_readLeft > 0f) return;
            _readLeft = activityPeriod;
            int n = _b.NeuronCount;
            if (n <= 0) return;
            if (_frame == null || _frame.Length < n) _frame = new ActivityRecord[n];
            _b.ReadFrame(_frame);
            int spikes = 0;
            for (int i = 0; i < n; i++) if (_frame[i].spike != 0) spikes++;
            float frac = (float)spikes / n;
            if (_act < 0f) { _act = _actRef = frac; return; }
            _act += (frac - _act) * (1f - Mathf.Exp(-activityPeriod / 1f));
            _actRef += (frac - _actRef) * (1f - Mathf.Exp(-activityPeriod / 30f));
        }

        // pos/neg/fix/closed in 0..1; all zero is the neutral rest pose.
        void Apply(float pos, float neg, float fix, float closed)
        {
            if (jaw)
            {
                var q = Quaternion.AngleAxis(maxJawDeg * pos, Vector3.right); // front drops
                jaw.localRotation = q * _jawRot;
                jaw.localPosition = jawHinge + q * (_jawPos - jawHinge);
            }
            float open = (1f - maxSquint * neg) * (1f + fixationWiden * fix) * (1f - 0.92f * closed);
            float tilt = maxTiltDeg * neg;
            if (eyeL)
            {
                eyeL.localRotation = _eyeLRot * Quaternion.Euler(0f, 0f, -tilt); // inner (+x) corner down
                eyeL.localScale = new Vector3(_eyeLScale.x, _eyeLScale.y * open, _eyeLScale.z);
            }
            if (eyeR)
            {
                eyeR.localRotation = _eyeRRot * Quaternion.Euler(0f, 0f, tilt);  // inner (-x) corner down
                eyeR.localScale = new Vector3(_eyeRScale.x, _eyeRScale.y * open, _eyeRScale.z);
            }
        }

        void OnDisable()
        {
            _b?.Dispose();
            _pos = _neg = _fix = 0f;
            _blinkT = -1f;
            if (_started) Apply(0f, 0f, 0f, 0f);
        }
    }
}
