// Scatters its child food around Caine and finds each piece a new spot when
// it grows back: on a ring around where he is now (so food stays within reach
// of a jaw that mostly turns rather than flies), at eye-ish heights, inside the
// arena, and clear of hazards.

using UnityEngine;

namespace Caine
{
    public class CaineFoodSpawner : MonoBehaviour
    {
        [Tooltip("Food appears around this (Caine); else around the spawner.")]
        public Transform around;
        public float minRadius = 2f, maxRadius = 7f;
        public float minHeight = 1.2f, maxHeight = 3.8f;
        [Tooltip("Half the size of the square arena floor (world units).")]
        public float arenaHalfSize = 23f;
        [Tooltip("Keep this far outside any hazard's reach.")]
        public float hazardClearance = 1f;
        public bool scatterOnStart = true;

        void Start()
        {
            foreach (var f in GetComponentsInChildren<CaineFood>(true))
            {
                f.spawner = this;
                if (scatterOnStart) f.PlaceAt(RandomSpot());
            }
        }

        public Vector3 RandomSpot()
        {
            Vector3 c = around ? around.position : transform.position;
            Vector3 p = c;
            for (int i = 0; i < 30; i++)
            {
                float a = Random.Range(0f, 2f * Mathf.PI);
                float r = Mathf.Sqrt(Random.Range(minRadius * minRadius, maxRadius * maxRadius)); // uniform in the ring
                p = new Vector3(
                    Mathf.Clamp(c.x + Mathf.Cos(a) * r, -arenaHalfSize, arenaHalfSize),
                    Random.Range(minHeight, maxHeight),
                    Mathf.Clamp(c.z + Mathf.Sin(a) * r, -arenaHalfSize, arenaHalfSize));
                if (!NearHazard(p)) return p;
            }
            return p;
        }

        bool NearHazard(Vector3 p)
        {
            foreach (var h in CaineHazard.All)
                if (h && h.HorizontalDistance(p) < h.radius + h.nearMargin + hazardClearance) return true;
            return false;
        }
    }
}
