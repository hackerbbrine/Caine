// A bright ball for Caine to look at — the in-body version of the engine's
// practice world. It drifts smoothly around in front of him, jumps somewhere
// new every few seconds, and blinks out of sight for 0.3–1 s now and then
// (while hidden it stays put, so finding it again is up to Caine's memory).
// The player can pick it up (CaineGrabber): while held it neither moves nor
// blinks; once let go it coasts if thrown, then glides back out to its orbit.

using UnityEngine;

namespace Caine
{
    public class CaineTarget : MonoBehaviour
    {
        [Tooltip("Who the ball wanders around (Caine).")]
        public Transform around;
        public float distance = 6f;
        [Tooltip("How far (degrees) from straight ahead the ball may wander.")]
        public float spreadYaw = 40f, spreadPitch = 25f;
        [Tooltip("Turn off to keep the ball in place (e.g. for a person to move it).")]
        public bool wander = true;

        Renderer[] _r;
        Vector3 _center, _forward;
        float _az, _el, _vaz, _vel;
        float _phaseLeft, _jumpLeft;
        bool _hidden;

        void Start()
        {
            _r = GetComponentsInChildren<Renderer>();
            _center = around ? around.position : Vector3.zero;
            _forward = around ? Vector3.ProjectOnPlane(around.forward, Vector3.up).normalized : Vector3.forward;
            Jump();
            _phaseLeft = Random.Range(1f, 3f);
            _jumpLeft = Random.Range(2f, 5f);
            IgnoreCaine();
        }

        // The ball moves by its transform, so it must never shove Caine's body.
        // Run again on release: CaineExpression may have added still colliders.
        void IgnoreCaine()
        {
            var mine = GetComponent<Collider>();
            if (!mine || !around) return;
            foreach (var c in around.GetComponentsInChildren<Collider>(true))
                if (c != mine) Physics.IgnoreCollision(mine, c);
        }

        // Move by `delta` but stop just short of the first wall or prop in the way
        // (Caine and the ball itself don't count). Returns false on a hit.
        bool SweepMove(Vector3 delta)
        {
            float dist = delta.magnitude;
            if (dist < 1e-6f) return true;
            var mine = GetComponent<Collider>();
            float radius = mine ? mine.bounds.extents.magnitude * 0.5f : 0.1f;
            var dir = delta / dist;
            float best = dist;
            bool hitSomething = false;
            foreach (var h in Physics.SphereCastAll(transform.position, radius, dir, dist, ~0, QueryTriggerInteraction.Ignore))
            {
                if (h.collider == mine || (around && h.transform.IsChildOf(around))) continue;
                if (h.distance < best) { best = h.distance; hitSomething = true; }
            }
            transform.position += dir * Mathf.Max(0f, best - 0.01f);
            return !hitSomething;
        }

        void Jump()
        {
            _az = Random.Range(-spreadYaw, spreadYaw);
            _el = Random.Range(-spreadPitch, spreadPitch);
        }

        // --- the player's hand ------------------------------------------------
        bool _held;
        Vector3 _flyVel, _returnFrom;
        float _flyLeft, _returnT = 1f;
        const float ReturnTime = 0.8f;

        /// <summary>True while someone is holding the ball.</summary>
        public bool Held => _held;

        /// <summary>
        /// Pause (held = true) or resume (false) the ball's own motion and hiding.
        /// On resume it shows itself, coasts along throwVelocity for a moment if
        /// it was thrown, then glides back out to its wander orbit from there.
        /// </summary>
        public void SetHeld(bool held, Vector3 throwVelocity = default(Vector3))
        {
            if (_r == null) _r = GetComponentsInChildren<Renderer>();
            _held = held;
            _hidden = false;
            foreach (var r in _r) r.enabled = true;
            _flyLeft = 0f;
            _returnT = 1f;
            if (held) return;
            IgnoreCaine();
            _vaz = _vel = 0f;
            _phaseLeft = Random.Range(1f, 3f);
            _jumpLeft = Random.Range(2f, 5f);
            _flyVel = throwVelocity;
            if (throwVelocity.sqrMagnitude > 0.01f) _flyLeft = 0.7f;
            else BeginReturn();
        }

        // Re-aim the wander at where the ball is now and glide there from here.
        void BeginReturn()
        {
            var off = transform.position - _center;
            var flat = Vector3.ProjectOnPlane(off, Vector3.up);
            if (flat.sqrMagnitude > 1e-6f)
            {
                _az = Mathf.Clamp(Vector3.SignedAngle(_forward, flat, Vector3.up), -spreadYaw, spreadYaw);
                _el = Mathf.Clamp(Mathf.Atan2(off.y, flat.magnitude) * Mathf.Rad2Deg, -spreadPitch, spreadPitch);
            }
            _returnFrom = transform.position;
            _returnT = 0f;
        }

        void Update()
        {
            if (!wander || _held) return;
            float dt = Time.deltaTime;
            if (_flyLeft > 0f)
            {
                // thrown: coast, slowing down, then come home
                bool free = SweepMove(_flyVel * dt);
                _flyVel *= Mathf.Exp(-dt / 0.4f);
                _flyLeft -= dt;
                if (!free || _flyLeft <= 0f) { _flyLeft = 0f; BeginReturn(); }
                return;
            }
            if (!_hidden)
            {
                // smooth drift: velocity is an OU process (degrees/s)
                float k = Mathf.Exp(-dt / 0.35f);
                _vaz = _vaz * k + Random.Range(-1f, 1f) * 40f * Mathf.Sqrt(dt);
                _vel = _vel * k + Random.Range(-1f, 1f) * 40f * Mathf.Sqrt(dt);
                _az = Mathf.Clamp(_az + _vaz * dt, -spreadYaw, spreadYaw);
                _el = Mathf.Clamp(_el + _vel * dt, -spreadPitch, spreadPitch);
                _jumpLeft -= dt;
                if (_jumpLeft <= 0f) { Jump(); _jumpLeft = Random.Range(2f, 5f); }
            }
            _phaseLeft -= dt;
            if (_phaseLeft <= 0f)
            {
                _hidden = !_hidden;
                _phaseLeft = _hidden ? Random.Range(0.3f, 1f) : Random.Range(1f, 3f);
                foreach (var r in _r) r.enabled = !_hidden;
            }
            var dir = Quaternion.AngleAxis(_az, Vector3.up) *
                      Quaternion.AngleAxis(-_el, Vector3.Cross(Vector3.up, _forward)) * _forward;
            var orbit = _center + dir * distance;
            if (_returnT < 1f)
            {
                _returnT = Mathf.Min(1f, _returnT + dt / ReturnTime);
                orbit = Vector3.Lerp(_returnFrom, orbit, Mathf.SmoothStep(0f, 1f, _returnT));
            }
            transform.position = orbit;
        }
    }
}
