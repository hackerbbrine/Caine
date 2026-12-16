// The player: walk into Caine's world (WASD + mouse, Space/Ctrl up/down,
// Shift to run). Right-click toggles mouse capture. Press F to grab or drop
// Caine's ball (it stops wandering while you hold it), so you can show it to
// him, hide it behind your back, or move it around.

using UnityEngine;

namespace Caine
{
    public class CainePlayer : MonoBehaviour
    {
        public float speed = 4f, runSpeed = 9f, lookSpeed = 2.5f;
        public CaineTarget ball;
        public float holdDistance = 2.5f;

        float _yaw, _pitch;
        bool _captured;
        bool _holding;

        void Start()
        {
            var e = transform.eulerAngles;
            _yaw = e.y;
            _pitch = e.x > 180f ? e.x - 360f : e.x;
        }

        void Update()
        {
            if (Input.GetMouseButtonDown(1)) SetCapture(!_captured);
            if (Input.GetKeyDown(KeyCode.Escape)) SetCapture(false);

            if (_captured)
            {
                _yaw += Input.GetAxis("Mouse X") * lookSpeed;
                _pitch = Mathf.Clamp(_pitch - Input.GetAxis("Mouse Y") * lookSpeed, -85f, 85f);
                transform.rotation = Quaternion.Euler(_pitch, _yaw, 0f);
            }

            float v = Input.GetKey(KeyCode.LeftShift) ? runSpeed : speed;
            Vector3 move = Vector3.zero;
            if (Input.GetKey(KeyCode.W)) move += transform.forward;
            if (Input.GetKey(KeyCode.S)) move -= transform.forward;
            if (Input.GetKey(KeyCode.D)) move += transform.right;
            if (Input.GetKey(KeyCode.A)) move -= transform.right;
            if (Input.GetKey(KeyCode.Space)) move += Vector3.up;
            if (Input.GetKey(KeyCode.LeftControl)) move -= Vector3.up;
            transform.position += move * v * Time.deltaTime;

            if (ball && Input.GetKeyDown(KeyCode.F))
            {
                _holding = !_holding;
                ball.wander = !_holding;
                foreach (var r in ball.GetComponentsInChildren<Renderer>()) r.enabled = true;
            }
            if (ball && _holding)
                ball.transform.position = transform.position + transform.forward * holdDistance;
        }

        void SetCapture(bool on)
        {
            _captured = on;
            Cursor.lockState = on ? CursorLockMode.Locked : CursorLockMode.None;
            Cursor.visible = !on;
        }
    }
}
