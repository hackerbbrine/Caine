// Writes Caine's senses into the engine each frame: two eye cameras → grayscale
// retina images, a fan of raycasts → the sense vector. Audio is left silent for
// now. See docs/UNITY_INTEGRATION.md.

using UnityEngine;

namespace Caine
{
    public class CaineSenseWriter : MonoBehaviour
    {
        public Camera leftEye;
        public Camera rightEye;
        [Tooltip("Max raycast distance for the sense vector (world units).")]
        public float rayRange = 50f;
        [Tooltip("Half-angle of the raycast fan, degrees.")]
        public float rayFanDeg = 60f;

        CaineBridge _b;
        RenderTexture _rtL, _rtR;
        Texture2D _tex;
        float[] _eyeL, _eyeR, _sense, _audio;
        int _w, _h;
        float _retry;

        void Start()
        {
            _b = new CaineBridge();
            TryOpen();
        }

        void TryOpen()
        {
            if (_b.Open()) Setup();
        }

        void Setup()
        {
            _w = Mathf.Max(1, _b.EyeW);
            _h = Mathf.Max(1, _b.EyeH);
            _rtL = new RenderTexture(_w, _h, 16, RenderTextureFormat.ARGB32);
            _rtR = new RenderTexture(_w, _h, 16, RenderTextureFormat.ARGB32);
            _rtL.Create();
            _rtR.Create();
            if (leftEye) { leftEye.targetTexture = _rtL; leftEye.enabled = false; }
            if (rightEye) { rightEye.targetTexture = _rtR; rightEye.enabled = false; }
            _tex = new Texture2D(_w, _h, TextureFormat.RGBA32, false);
            _eyeL = new float[_w * _h];
            _eyeR = new float[_w * _h];
            _sense = new float[Mathf.Max(0, _b.SenseVecN)];
            _audio = new float[Mathf.Max(0, _b.AudioSamples)];
        }

        void LateUpdate()
        {
            if (!_b.IsOpen)
            {
                _retry -= Time.deltaTime;
                if (_retry <= 0f) { _retry = 1f; TryOpen(); }
                return;
            }
            if (!_b.EngineAlive) { _b.Dispose(); _b = new CaineBridge(); return; }

            CaptureEye(leftEye, _rtL, _eyeL);
            CaptureEye(rightEye, _rtR, _eyeR);
            FillSenseVector(_sense);
            _b.WriteSenses(_sense, _audio, _eyeL, _eyeR);
        }

        void CaptureEye(Camera cam, RenderTexture rt, float[] buf)
        {
            if (cam == null) return;
            cam.Render();
            var prev = RenderTexture.active;
            RenderTexture.active = rt;
            _tex.ReadPixels(new Rect(0, 0, _w, _h), 0, 0, false);
            RenderTexture.active = prev;
            var px = _tex.GetPixels();
            for (int i = 0; i < buf.Length && i < px.Length; i++)
                buf[i] = px[i].grayscale; // [0,1]
        }

        void FillSenseVector(float[] buf)
        {
            int n = buf.Length;
            if (n == 0) return;
            Vector3 origin = transform.position;
            for (int i = 0; i < n; i++)
            {
                float t = n == 1 ? 0.5f : (float)i / (n - 1);
                float ang = Mathf.Lerp(-rayFanDeg, rayFanDeg, t);
                Vector3 dir = Quaternion.AngleAxis(ang, transform.up) * transform.forward;
                buf[i] = Physics.Raycast(origin, dir, out var hit, rayRange)
                    ? 1f - Mathf.Clamp01(hit.distance / rayRange) // near = high
                    : 0f;
            }
        }

        void OnDisable()
        {
            if (_rtL) _rtL.Release();
            if (_rtR) _rtR.Release();
            _b?.Dispose();
        }
    }
}
