// A piece of food: a small glowing fruit/candy that bobs and turns in the air.
// Caine eats it by holding it in the centre of his view, close enough, for
// about a second (CaineEating); while he does it shrinks and glows brighter.
// Once eaten it is gone for a while, then grows back somewhere new (placed by
// its CaineFoodSpawner, if it has one).

using System.Collections.Generic;
using UnityEngine;

namespace Caine
{
    public class CaineFood : MonoBehaviour
    {
        /// Food that can be eaten right now.
        public static readonly List<CaineFood> Active = new List<CaineFood>();

        [Range(0f, 1f)] public float nutrition = 0.25f;
        [Tooltip("Seconds until it grows back after being eaten (min, max).")]
        public Vector2 respawnSeconds = new Vector2(8f, 15f);
        public float bobHeight = 0.12f;
        public float spinDegPerSec = 90f;
        [HideInInspector] public CaineFoodSpawner spawner;

        public bool Available { get; private set; } = true;
        /// How far through being eaten it is, [0,1] (set by CaineEating).
        public float Progress { get; set; }

        Renderer[] _r;
        Collider[] _c;
        Light _light;
        float _lightIntensity, _phase, _respawnLeft;
        Vector3 _home, _scale0;

        void Awake()
        {
            _r = GetComponentsInChildren<Renderer>();
            _c = GetComponentsInChildren<Collider>();
            _light = GetComponentInChildren<Light>();
            if (_light) _lightIntensity = _light.intensity;
            _home = transform.position;
            _scale0 = transform.localScale;
            _phase = Random.value * 10f;
        }

        void OnEnable() { if (Available && !Active.Contains(this)) Active.Add(this); }
        void OnDisable() => Active.Remove(this);

        void Update()
        {
            float dt = Time.deltaTime;
            if (!Available)
            {
                if ((_respawnLeft -= dt) <= 0f) Respawn();
                return;
            }
            _phase += dt;
            transform.position = _home + Vector3.up * (Mathf.Sin(_phase * 2f) * bobHeight);
            transform.Rotate(0f, spinDegPerSec * dt, 0f, Space.World);
            transform.localScale = _scale0 * (1f - 0.5f * Progress);
            if (_light) _light.intensity = _lightIntensity * (1f + 2f * Progress);
        }

        /// Put it (its resting point) here.
        public void PlaceAt(Vector3 p)
        {
            _home = p;
            transform.position = p;
        }

        /// Eat it: returns the nutrition (0 if it was already gone).
        public float Consume()
        {
            if (!Available) return 0f;
            Available = false;
            Active.Remove(this);
            Progress = 0f;
            transform.localScale = _scale0;
            Show(false);
            _respawnLeft = Random.Range(respawnSeconds.x, respawnSeconds.y);
            return nutrition;
        }

        void Respawn()
        {
            if (spawner) PlaceAt(spawner.RandomSpot());
            Available = true;
            if (!Active.Contains(this)) Active.Add(this);
            Show(true);
        }

        void Show(bool on)
        {
            foreach (var r in _r) if (r) r.enabled = on;
            foreach (var c in _c) if (c) c.enabled = on;
            if (_light) _light.enabled = on;
        }
    }
}
