// Writes Caine's senses into the engine each frame: two eye cameras → grayscale
// retina images, a fan of raycasts → the sense vector. Audio is left silent for
// now. See docs/UNITY_INTEGRATION.md.
//
// Each eye is rendered `supersample`× larger and box-averaged down to the
// engine's tiny retina, so an object covers pixels smoothly (like light on
// photoreceptors) instead of aliasing on/off. Rows are sent top row first —
// the engine's convention (Unity textures start at the bottom).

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
        [Tooltip("Render each eye this many times larger, then average down.")]
        public int supersample = 4;
        [Tooltip("What the eye cameras can see.")]
        public LayerMask eyeMask = ~0;

        CaineBridge _b;
        RenderTexture _rtL, _rtR;
        Texture2D _tex;
        float[] _eyeL, _eyeR, _sense, _audio;
        int _w, _h, _ss;
        float _retry;

        void Start()
        {
            _b = new CaineBridge();
            TryOpen();
        }

        void TryOpen()
        {
            if (!_b.Open()) return;
            // A bridge file left by an engine that has exited: don't set up
            // eyes for it (this retries every second until an engine is there).
            if (!_b.EngineAlive) { _b.Close(); return; }
            Setup();
        }

        // Called on every (re)connection: the engine may have restarted with a
        // different retina, so rebuild — but free the old textures first, or
        // each reconnect leaks two render textures and a Texture2D.
        void Setup()
        {
            FreeEyes();
            _w = Mathf.Max(1, _b.EyeW);
            _h = Mathf.Max(1, _b.EyeH);
            _ss = Mathf.Max(1, supersample);
            _rtL = new RenderTexture(_w * _ss, _h * _ss, 16, RenderTextureFormat.ARGB32);
            _rtR = new RenderTexture(_w * _ss, _h * _ss, 16, RenderTextureFormat.ARGB32);
            _rtL.Create();
            _rtR.Create();
            if (leftEye) { leftEye.targetTexture = _rtL; leftEye.enabled = false; leftEye.cullingMask = eyeMask; }
            if (rightEye) { rightEye.targetTexture = _rtR; rightEye.enabled = false; rightEye.cullingMask = eyeMask; }
            _tex = new Texture2D(_w * _ss, _h * _ss, TextureFormat.RGBA32, false);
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
            _b.Poll(); // refreshes EngineAlive (it is only read from the header)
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
            int W = _w * _ss, H = _h * _ss;
            _tex.ReadPixels(new Rect(0, 0, W, H), 0, 0, false);
            RenderTexture.active = prev;
            var px = _tex.GetPixels(); // row 0 = bottom of the image
            float inv = 1f / (_ss * _ss);
            for (int y = 0; y < _h; y++)       // y = 0: top retina row
            {
                int sy0 = (_h - 1 - y) * _ss;  // its block of texture rows
                for (int x = 0; x < _w; x++)
                {
                    float sum = 0f;
                    for (int dy = 0; dy < _ss; dy++)
                        for (int dx = 0; dx < _ss; dx++)
                            sum += px[(sy0 + dy) * W + x * _ss + dx].grayscale;
                    buf[y * _w + x] = sum * inv; // [0,1]
                }
            }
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

        void FreeEyes()
        {
            if (leftEye && leftEye.targetTexture == _rtL) leftEye.targetTexture = null;
            if (rightEye && rightEye.targetTexture == _rtR) rightEye.targetTexture = null;
            if (_rtL) { _rtL.Release(); Destroy(_rtL); }
            if (_rtR) { _rtR.Release(); Destroy(_rtR); }
            if (_tex) Destroy(_tex);
            _rtL = _rtR = null;
            _tex = null;
        }

        void OnDisable()
        {
            FreeEyes();
            _b?.Dispose();
        }
    }
}
