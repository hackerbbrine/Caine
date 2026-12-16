// A crackling electric zone: a column of arcing light over a scorched disc.
// It hurts to be near it, and to look into it. Exposure in [0,1] is the larger
// of how close he is (1 inside the column, fading to 0 `nearMargin` outside it)
// and how squarely he faces it from within `faceRange` (scaled by faceWeight).
// Exposure drains energy steadily, holds a dull ache, and draws zaps — sudden
// hurts that startle him (random, more often the more exposed he is).
//
// The arcs are drawn for people; by default they are not on Caine's eye layer
// (see CaineSceneBuilder), so he feels the hazard rather than seeing it.

using System.Collections.Generic;
using UnityEngine;

namespace Caine
{
    public class CaineHazard : MonoBehaviour
    {
        public static readonly List<CaineHazard> All = new List<CaineHazard>();

        [Tooltip("Caine's interior (who gets hurt).")]
        public CaineInterior victim;
        [Tooltip("Where he looks from (for 'facing it'); else the victim's transform.")]
        public Camera eye;

        [Header("Shape")]
        public float radius = 1.5f;
        public float height = 3.5f;
        [Tooltip("Exposure fades from 1 at the column's edge to 0 this far outside it.")]
        public float nearMargin = 2.5f;

        [Header("Facing it")]
        public float faceRange = 9f;
        [Tooltip("Half-angle (deg) of the cone in which he counts as facing it.")]
        public float faceAngle = 20f;
        [Tooltip("Facing it squarely, close by, is this fraction of being inside it.")]
        [Range(0f, 1f)] public float faceWeight = 0.5f;

        [Header("Harm")]
        [Tooltip("Energy drained per second at full exposure.")]
        public float drainPerSecond = 0.04f;
        [Tooltip("Steady ache (pain level) at full exposure.")]
        public float ache = 0.3f;
        [Tooltip("Zaps per second at full exposure.")]
        public float zapRate = 1.5f;
        public float zapPain = 0.6f;
        public float zapEnergy = 0.02f;

        [Header("Look")]
        public Color arcColor = new Color(0.55f, 0.8f, 1f);
        public int arcs = 5;
        public bool crackleSound = true;

        public float Exposure { get; private set; }

        LineRenderer[] _arcs;
        LineRenderer _zap;
        Light _light;
        float _rearc, _zapShow;

        void OnEnable() { if (!All.Contains(this)) All.Add(this); }
        void OnDisable() => All.Remove(this);

        void Start()
        {
            var mat = new Material(Shader.Find("Sprites/Default"));
            _arcs = new LineRenderer[Mathf.Max(0, arcs)];
            for (int i = 0; i < _arcs.Length; i++) _arcs[i] = MakeLine("Arc" + i, mat, 0.05f, 10);
            _zap = MakeLine("Zap", mat, 0.08f, 12);
            _zap.enabled = false;

            var lgo = new GameObject("Glow");
            lgo.transform.SetParent(transform, false);
            lgo.transform.localPosition = Vector3.up * (height * 0.5f);
            _light = lgo.AddComponent<Light>();
            _light.type = LightType.Point;
            _light.color = arcColor;
            _light.range = radius * 4f;
            _light.intensity = 2f;

            if (crackleSound) AddCrackle();
        }

        LineRenderer MakeLine(string name, Material mat, float width, int points)
        {
            var go = new GameObject(name);
            go.transform.SetParent(transform, false);
            go.layer = gameObject.layer; // seen by Caine only if the hazard is
            var lr = go.AddComponent<LineRenderer>();
            lr.sharedMaterial = mat;
            lr.positionCount = points;
            lr.startWidth = width;
            lr.endWidth = width * 0.4f;
            lr.startColor = Color.white;
            lr.endColor = arcColor;
            lr.useWorldSpace = true;
            return lr;
        }

        /// Horizontal distance from p to the column's axis.
        public float HorizontalDistance(Vector3 p)
        {
            Vector3 d = p - transform.position;
            d.y = 0f;
            return d.magnitude;
        }

        void Update()
        {
            float dt = Time.deltaTime;
            Animate(dt);
            if (!victim) return;

            Vector3 body = victim.transform.position;
            float outside = HorizontalDistance(body) - radius;
            float above = body.y - (transform.position.y + height);
            float gap = Mathf.Max(outside, above, 0f);
            float near = nearMargin > 0f ? 1f - Mathf.Clamp01(gap / nearMargin) : (gap <= 0f ? 1f : 0f);

            float face = 0f;
            Transform look = eye ? eye.transform : victim.transform;
            Vector3 core = transform.position + Vector3.up * (height * 0.5f);
            Vector3 to = core - look.position;
            float dist = to.magnitude;
            if (dist > 1e-3f && dist <= faceRange)
            {
                float ang = Vector3.Angle(look.forward, to);
                if (ang <= faceAngle)
                    face = faceWeight * (1f - ang / faceAngle) * (1f - dist / faceRange);
            }

            Exposure = Mathf.Clamp01(Mathf.Max(near, face));
            victim.ReportHazard(Exposure);
            if (Exposure <= 0f) return;
            victim.Drain(drainPerSecond * Exposure * dt);
            victim.Ache(ache * Exposure);
            if (Random.value < zapRate * Exposure * dt) Zap(body);
        }

        void Zap(Vector3 body)
        {
            victim.Hurt(zapPain * (0.5f + 0.5f * Exposure));
            victim.Drain(zapEnergy);
            Vector3 from = transform.position + new Vector3(
                Random.Range(-radius, radius) * 0.5f, Random.Range(0.3f, height), Random.Range(-radius, radius) * 0.5f);
            Bolt(_zap, from, body, 0.4f);
            _zap.enabled = true;
            _zapShow = 0.12f;
            if (_light) _light.intensity = 8f;
        }

        void Animate(float dt)
        {
            if ((_rearc -= dt) <= 0f)
            {
                _rearc = Random.Range(0.04f, 0.1f);
                foreach (var lr in _arcs)
                {
                    float a = Random.Range(0f, 2f * Mathf.PI);
                    float r = Random.Range(0f, radius);
                    Vector3 b = transform.position + new Vector3(Mathf.Cos(a) * r, 0.05f, Mathf.Sin(a) * r);
                    a += Random.Range(-1f, 1f);
                    r = Random.Range(0f, radius);
                    Vector3 t = transform.position + new Vector3(Mathf.Cos(a) * r, Random.Range(0.5f, 1f) * height, Mathf.Sin(a) * r);
                    Bolt(lr, b, t, 0.25f);
                    lr.enabled = Random.value < 0.8f;
                }
            }
            if (_zapShow > 0f && (_zapShow -= dt) <= 0f) _zap.enabled = false;
            if (_light) _light.intensity = Mathf.Lerp(_light.intensity, Random.Range(1.2f, 3f), 10f * dt);
        }

        static void Bolt(LineRenderer lr, Vector3 a, Vector3 b, float jitter)
        {
            int n = lr.positionCount;
            for (int i = 0; i < n; i++)
            {
                float t = n == 1 ? 0f : (float)i / (n - 1);
                Vector3 p = Vector3.Lerp(a, b, t);
                if (i > 0 && i < n - 1) p += Random.insideUnitSphere * jitter;
                lr.SetPosition(i, p);
            }
        }

        // A looping procedural crackle (sparse clicks and hiss) — for people.
        void AddCrackle()
        {
            const int rate = 22050;
            var data = new float[rate]; // 1 s loop
            for (int i = 0; i < data.Length; i++)
            {
                float s = (Random.value * 2f - 1f) * 0.04f;              // hiss
                if (Random.value < 0.004f) s += Random.Range(-0.9f, 0.9f); // click
                data[i] = s;
            }
            var clip = AudioClip.Create("Crackle", data.Length, 1, rate, false);
            clip.SetData(data, 0);
            var src = gameObject.AddComponent<AudioSource>();
            src.clip = clip;
            src.loop = true;
            src.spatialBlend = 1f;
            src.minDistance = 1.5f;
            src.maxDistance = 20f;
            src.volume = 0.5f;
            src.Play();
        }
    }
}
