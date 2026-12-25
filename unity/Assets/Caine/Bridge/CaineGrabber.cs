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
        float _dist;
        bool _hadGravity;
        Collider _self;
        Collider[] _heldCols;

        public bool Holding => _held != null;

        void Awake() { _self = GetComponent<Collider>(); }

        Vector3 HoldPoint => transform.position + transform.forward * _dist;

        void Update()
        {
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

        // The ball is moved here, after the player has moved this frame.
        void LateUpdate()
        {
            if (!_ball) return;
            float k = 1f - Mathf.Exp(-follow * Time.deltaTime);
            _ball.transform.position = Vector3.Lerp(_ball.transform.position, HoldPoint, k);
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
            else if (rb && !rb.isKinematic)
            {
                _rb = rb;
                _held = rb.transform;
                _hadGravity = rb.useGravity;
                rb.useGravity = false;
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
        }

        void Release(Vector3 velocity)
        {
            if (_rb)
            {
                _rb.useGravity = _hadGravity;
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
