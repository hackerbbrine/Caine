// The player's hands: look at something loose within reach and press E to pick
// it up (it floats in front of you and follows your view smoothly), E again to
// set it down, left mouse to throw it. Works on any non-kinematic Rigidbody
// (the crates, the drum, the pedestal) and on Caine's ball, which has no
// physics of its own: while you hold it the ball's wandering and blinking
// pause (CaineTarget.SetHeld), and when you let go it carries on from there.
// F still works as E, for old habits. Lives on the player camera.

using UnityEngine;

namespace Caine
{
    public class CaineGrabber : MonoBehaviour
    {
        [Tooltip("How far you can reach (metres from the eye to the object's surface).")]
        public float reach = 3f;
        [Tooltip("Where a held thing floats: at least this far ahead, further if it is big.")]
        public float holdDistance = 2f;
        [Tooltip("How quickly a held thing catches up with the hold point (1/s).")]
        public float follow = 12f;
        public float maxFollowSpeed = 20f;
        public float throwSpeed = 14f;
        [Tooltip("A held thing that gets stuck this far from your hands is dropped.")]
        public float breakDistance = 4f;

        Rigidbody _rb;          // held physics object, or
        CaineTarget _ball;      // held ball (moved by hand, no physics)
        Transform _held;
        float _dist, _ballRadius;
        bool _hadGravity;
        CollisionDetectionMode _hadMode;
        Collider _self;
        Collider[] _heldCols;

        public bool Holding => _held != null;

        void Awake() { _self = GetComponent<Collider>(); }

        Vector3 HoldPoint => transform.position + transform.forward * _dist;

        void Update()
        {
            // the held thing was destroyed: let go of it (restores collisions)
            if (_heldCols != null && !_held) Release(Vector3.zero);

            if (Input.GetKeyDown(KeyCode.E) || Input.GetKeyDown(KeyCode.F))
            {
                if (_held) Release(Vector3.zero);
                else TryGrab();
            }
            else if (_held && Input.GetMouseButtonDown(0))
            {
                Release(transform.forward * throwSpeed);
            }
        }

        // The ball is moved here, after the player has moved this frame. It has
        // no physics of its own, so its move is swept: it stops at walls, props
        // and Caine instead of passing through them (a collider teleported into
        // Caine's body would shove him). Stuck too far behind something, it
        // is let go, like a physics object.
        void LateUpdate()
        {
            if (!_ball) return;
            Vector3 from = _ball.transform.position;
            if ((HoldPoint - from).magnitude > breakDistance) { Release(Vector3.zero); return; }
            float k = 1f - Mathf.Exp(-follow * Time.deltaTime);
            Vector3 to = Vector3.Lerp(from, HoldPoint, k);
            Vector3 d = to - from;
            float len = d.magnitude;
            if (len > 1e-5f && SweepBall(from, d / len, len, out float free))
                to = from + d / len * free;
            _ball.transform.position = to;
        }

        // Nearest obstacle along the ball's move (ignoring the ball itself, the
        // player, triggers, and anything it already overlaps).
        bool SweepBall(Vector3 from, Vector3 dir, float len, out float free)
        {
            free = len;
            bool blocked = false;
            var hits = Physics.SphereCastAll(from, _ballRadius, dir, len, ~0, QueryTriggerInteraction.Ignore);
            foreach (var h in hits)
            {
                if (h.distance <= 0f || h.collider == _self || IsHeld(h.collider)) continue;
                float f = Mathf.Max(0f, h.distance - 0.01f);
                if (f < free) { free = f; blocked = true; }
            }
            return blocked;
        }

        bool IsHeld(Collider c)
        {
            if (_heldCols != null) foreach (var h in _heldCols) if (h == c) return true;
            return false;
        }

        void FixedUpdate()
        {
            if (!_rb) return;
            Vector3 to = HoldPoint - _rb.position;
            if (to.magnitude > breakDistance) { Release(Vector3.zero); return; }
            _rb.linearVelocity = Vector3.ClampMagnitude(to * follow, maxFollowSpeed);
            _rb.angularVelocity *= 0.85f;
        }

        void TryGrab()
        {
            if (!Physics.Raycast(transform.position, transform.forward, out var hit, reach,
                                 ~0, QueryTriggerInteraction.Ignore))
                return;
            var ball = hit.collider.GetComponentInParent<CaineTarget>();
            var rb = hit.rigidbody;
            if (ball)
            {
                _ball = ball;
                _held = ball.transform;
                ball.SetHeld(true);
            }
            // Caine's own body is a non-kinematic Rigidbody too, but he is not a prop
            else if (rb && !rb.isKinematic && !rb.GetComponent<CaineGaze>() && !rb.GetComponent<CaineSenseWriter>())
            {
                _rb = rb;
                _held = rb.transform;
                _hadGravity = rb.useGravity;
                rb.useGravity = false;
                // it is driven at up to maxFollowSpeed: sweep it so it can't
                // tunnel through a wall (restored on release)
                _hadMode = rb.collisionDetectionMode;
                rb.collisionDetectionMode = CollisionDetectionMode.ContinuousDynamic;
                rb.WakeUp();
            }
            else return;

            // Float it far enough out that it doesn't fill the view.
            float size = 0f;
            foreach (var r in _held.GetComponentsInChildren<Renderer>())
                size = Mathf.Max(size, r.bounds.extents.magnitude);
            _dist = Mathf.Max(holdDistance, size + 0.6f);

            _heldCols = _held.GetComponentsInChildren<Collider>();
            if (_self) foreach (var c in _heldCols) Physics.IgnoreCollision(c, _self, true);
            _ballRadius = 0f;
            if (_ball)
                foreach (var c in _heldCols)
                    if (!c.isTrigger) _ballRadius = Mathf.Max(_ballRadius, c.bounds.extents.x, c.bounds.extents.y, c.bounds.extents.z);
        }

        void Release(Vector3 velocity)
        {
            if (_rb)
            {
                _rb.useGravity = _hadGravity;
                _rb.collisionDetectionMode = _hadMode;
                // heavy things leave the hand slower
                _rb.linearVelocity = velocity * Mathf.Clamp(3f / _rb.mass, 0.25f, 1f);
            }
            if (_ball) _ball.SetHeld(false, velocity);
            if (_self && _heldCols != null)
                foreach (var c in _heldCols) if (c) Physics.IgnoreCollision(c, _self, false);
            _rb = null; _ball = null; _held = null; _heldCols = null;
        }

        void OnDisable() { if (_held) Release(Vector3.zero); }
    }
}
