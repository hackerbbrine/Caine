// How Caine eats: no hands, so he eats what he holds in the centre of his view,
// close enough, for about a second. "Centre of view" is cyclopean — the mean of
// the food's offset in his two eyes, in the same [-1,1] field-of-view units as
// the teacher block. A brief slip of gaze doesn't reset the hold (it leaks
// back), but switching to another piece does. When a piece is eaten his jaw
// chomps and his interior gets the energy.
//
// Eating works by geometry whether or not his eyes can see the food (by
// default the food is not on his eye layer; see CaineSceneBuilder).

using UnityEngine;

namespace Caine
{
    public class CaineEating : MonoBehaviour
    {
        public Camera leftEye, rightEye;
        public CaineInterior interior;
        [Tooltip("Chomps when he eats (optional).")]
        public Transform jaw;
        [Tooltip("How central food must be: radius in [-1,1] field-of-view units.")]
        public float centerRadius = 0.25f;
        [Tooltip("How close (world units, from his eyes).")]
        public float eatDistance = 4f;
        public float holdSeconds = 1f;
        [Tooltip("When the food slips out of the centre, the hold leaks away this fast (s per s).")]
        public float leakRate = 2f;

        public CaineFood Current { get; private set; }
        public float Held01 => holdSeconds > 0f ? Mathf.Clamp01(_held / holdSeconds) : 1f;

        float _held, _chomp;
        Vector3 _jawScale;

        void Start()
        {
            if (!interior) interior = GetComponent<CaineInterior>();
            if (jaw) _jawScale = jaw.localScale;
        }

        void Update()
        {
            float dt = Time.deltaTime;
            var best = PickCentral();
            if (best && best != Current)
            {
                if (Current) Current.Progress = 0f;
                Current = best;
                _held = 0f;
            }
            if (Current)
            {
                if (best == Current) _held += dt;
                else _held = Mathf.Max(0f, _held - leakRate * dt);
                if (!Current.Available || (_held <= 0f && best != Current))
                {
                    Current.Progress = 0f;
                    Current = null;
                    _held = 0f;
                }
                else
                {
                    Current.Progress = Held01;
                    if (_held >= holdSeconds)
                    {
                        float n = Current.Consume();
                        if (interior && n > 0f) interior.Eat(n);
                        Current = null;
                        _held = 0f;
                        _chomp = 0.35f;
                    }
                }
            }

            if (jaw && _chomp > 0f)
            {
                _chomp -= dt;
                float s = Mathf.Sin(Mathf.Clamp01(_chomp / 0.35f) * Mathf.PI * 2f); // two quick bites
                jaw.localScale = new Vector3(_jawScale.x, _jawScale.y * (1f - 0.35f * Mathf.Abs(s)), _jawScale.z);
                if (_chomp <= 0f) jaw.localScale = _jawScale;
            }
        }

        // The available food nearest the centre of his view, within reach and
        // not hidden behind something; null if none qualifies.
        CaineFood PickCentral()
        {
            var eyeA = leftEye ? leftEye : rightEye;
            if (!eyeA) return null;
            var eyeB = rightEye ? rightEye : eyeA;
            Vector3 from = (eyeA.transform.position + eyeB.transform.position) * 0.5f;
            CaineFood best = null;
            float bestR = centerRadius;
            foreach (var f in CaineFood.Active)
            {
                if (!f || !f.Available) continue;
                Vector3 p = f.transform.position;
                if (Vector3.Distance(from, p) > eatDistance) continue;
                Vector3 a = eyeA.WorldToViewportPoint(p), b = eyeB.WorldToViewportPoint(p);
                if (a.z <= 0f || b.z <= 0f) continue;
                float tx = (a.x + b.x) - 1f, ty = (a.y + b.y) - 1f; // mean of (2v-1)
                float r = Mathf.Sqrt(tx * tx + ty * ty);
                if (r > bestR || Occluded(from, f)) continue;
                best = f;
                bestR = r;
            }
            return best;
        }

        bool Occluded(Vector3 from, CaineFood f)
        {
            if (!Physics.Linecast(from, f.transform.position, out var hit, ~0, QueryTriggerInteraction.Ignore))
                return false;
            var t = hit.transform;
            return !(t == f.transform || t.IsChildOf(f.transform) || t.IsChildOf(transform));
        }

        void OnDisable()
        {
            if (Current) Current.Progress = 0f;
            if (jaw && _jawScale != Vector3.zero) jaw.localScale = _jawScale;
        }
    }
}
