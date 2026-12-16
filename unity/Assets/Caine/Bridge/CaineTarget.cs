// A bright ball for Caine to look at — the in-body version of the engine's
// practice world. It drifts smoothly around in front of him, jumps somewhere
// new every few seconds, and blinks out of sight for 0.3–1 s now and then
// (while hidden it stays put, so finding it again is up to Caine's memory).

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
        }

        void Jump()
        {
            _az = Random.Range(-spreadYaw, spreadYaw);
            _el = Random.Range(-spreadPitch, spreadPitch);
        }

        void Update()
        {
            if (!wander) return;
            float dt = Time.deltaTime;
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
            transform.position = _center + dir * distance;
        }
    }
}
