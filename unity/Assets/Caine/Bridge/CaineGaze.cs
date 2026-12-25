// Caine's gaze: turns the floating jaw (eyes and all) by the engine's gaze
// decisions — one step per decision, the same step size the brain learned
// with in the engine's practice world. Also reports to the engine's tutor
// where the target really is relative to the centre of gaze (bridge v4); the
// brain itself never gets that, only what its eyes see.

using UnityEngine;

namespace Caine
{
    public class CaineGaze : MonoBehaviour
    {
        [Tooltip("Reference eye: the teacher measures the target's offset in this camera's view.")]
        public Camera eye;
        [Tooltip("What Caine is learning to look at (optional).")]
        public Transform target;
        [Tooltip("One gaze step, as a fraction of the half field of view (engine world: 0.18).")]
        public float stepFraction = 0.18f;
        public float maxPitch = 60f;

        CaineBridge _b;
        Rigidbody _body;
        readonly float[] _g = new float[CaineBridge.GAZE];
        float _yaw, _pitch, _retry;
        Renderer[] _targetRenderers;

        void Start()
        {
            _body = GetComponent<Rigidbody>();
            _yaw = transform.eulerAngles.y;
            _pitch = 0f;
            if (target) _targetRenderers = target.GetComponentsInChildren<Renderer>();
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
            _b.Poll();
            if (!_b.EngineAlive) { _b.Dispose(); _b = new CaineBridge(); return; }

            if (eye && _b.ReadGaze(_g))
            {
                float halfV = eye.fieldOfView * 0.5f;
                float halfH = Camera.VerticalToHorizontalFieldOfView(eye.fieldOfView, eye.aspect) * 0.5f;
                _yaw += (_g[1] - _g[0]) * stepFraction * halfH;    // right − left
                _pitch -= (_g[2] - _g[3]) * stepFraction * halfV;  // up looks up (negative pitch)
                _pitch = Mathf.Clamp(_pitch, -maxPitch, maxPitch);
            }
            var rot = Quaternion.Euler(_pitch, _yaw, 0f);
            if (_body) _body.MoveRotation(rot); else transform.rotation = rot;

            if (eye && target) Teach();
        }

        // The tutor's privileged view: the target's offset in [-1,1] field-of-view
        // units (+x right, +y up) and whether Caine can actually see it.
        void Teach()
        {
            Vector3 vp = eye.WorldToViewportPoint(target.position);
            float tx = vp.x * 2f - 1f, ty = vp.y * 2f - 1f;
            bool shown = _targetRenderers == null || _targetRenderers.Length == 0 || _targetRenderers[0].enabled;
            bool inView = vp.z > 0f && Mathf.Abs(tx) <= 1f && Mathf.Abs(ty) <= 1f;
            bool clear = true;
            // occluded only by what the eyes can actually see (their culling mask)
            if (Physics.Linecast(eye.transform.position, target.position, out var hit, eye.cullingMask, QueryTriggerInteraction.Ignore))
                clear = hit.transform == target || hit.transform.IsChildOf(target);
            if (vp.z <= 0f)
            {
                // Behind the eye the projection mirrors x and y, so take the side
                // from the target's direction in the eye's own frame: far off to
                // that side, at its true elevation (in the same FOV units).
                Vector3 d = eye.transform.InverseTransformDirection(target.position - eye.transform.position);
                tx = d.x >= 0f ? 1f : -1f;
                float tanHalfV = Mathf.Tan(eye.fieldOfView * 0.5f * Mathf.Deg2Rad);
                ty = d.y / (Mathf.Max(Mathf.Abs(d.z), 1e-3f) * tanHalfV);
            }
            _b.WriteTeacher(Mathf.Clamp(tx, -1f, 1f), Mathf.Clamp(ty, -1f, 1f), shown && inView && clear);
        }

        void OnDisable()
        {
            _b?.ClearTeacher(); // the engine must not keep learning from our last reading
            _b?.Dispose();
        }
    }
}
