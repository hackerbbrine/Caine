// Reads the engine's decoded motor state and moves Caine. No limbs: six push-
// button controls (forward, back, left, right, up, down) become forces on a
// floating Rigidbody. See docs/UNITY_INTEGRATION.md.

using UnityEngine;

namespace Caine
{
    [RequireComponent(typeof(Rigidbody))]
    public class CaineMotor : MonoBehaviour
    {
        [Tooltip("Force per unit activation.")]
        public float force = 10f;
        [Tooltip("Also turn toward the net horizontal movement.")]
        public bool faceMotion = true;

        Rigidbody _body;
        CaineBridge _b;
        readonly float[] _act = new float[CaineBridge.CONTROLS];
        readonly uint[] _pressed = new uint[CaineBridge.CONTROLS];
        float _retry;

        void Start()
        {
            _body = GetComponent<Rigidbody>();
            _body.useGravity = false; // a floating jaw
            _b = new CaineBridge();
            _b.Open();
        }

        void FixedUpdate()
        {
            if (!_b.IsOpen)
            {
                _retry -= Time.fixedDeltaTime;
                if (_retry <= 0f) { _retry = 1f; _b.Open(); }
                return;
            }
            _b.Poll(); // refreshes EngineAlive (it is only read from the header)
            if (!_b.EngineAlive) { _b.Dispose(); _b = new CaineBridge(); return; }

            _b.ReadMotor(_act, _pressed);
            // 0 fwd, 1 back, 2 left, 3 right, 4 up, 5 down
            Vector3 f =
                transform.forward * (_act[0] - _act[1]) +
                transform.right * (_act[3] - _act[2]) +
                transform.up * (_act[4] - _act[5]);
            _body.AddForce(f * force, ForceMode.Acceleration);

            if (faceMotion)
            {
                Vector3 flat = new Vector3(_body.linearVelocity.x, 0f, _body.linearVelocity.z);
                if (flat.sqrMagnitude > 0.04f)
                {
                    var target = Quaternion.LookRotation(flat.normalized, Vector3.up);
                    _body.MoveRotation(Quaternion.Slerp(_body.rotation, target, 0.1f));
                }
            }
        }

        void OnDisable() => _b?.Dispose();
    }
}
