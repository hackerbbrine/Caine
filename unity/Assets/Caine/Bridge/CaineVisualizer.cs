// Phase 0 placeholder visualizer: draws one instanced point per neuron,
// colored by membrane potential, via DrawMeshInstancedIndirect so a million
// points cost one draw call. This is the seed of the Phase 5 visualizer.
//
// NOTE: not yet run inside Unity (Unity not installed in dev env). Attach to an
// empty GameObject, assign a small quad mesh and a material using Caine/Points.
//
// Setup: add component → set PointMesh (a built-in Quad) and PointMaterial
// (material with shader "Caine/Points"). Press Play with the engine running.

using UnityEngine;

namespace Caine
{
    public class CaineVisualizer : MonoBehaviour
    {
        public Mesh pointMesh;
        public Material pointMaterial;
        [Tooltip("World scale applied to engine neuron coordinates.")]
        public float worldScale = 0.1f;
        [Tooltip("Size of each neuron point.")]
        public float pointSize = 0.05f;

        CaineBridge _bridge;
        ActivityRecord[] _cpu;
        ComputeBuffer _buffer;      // ActivityRecord[]
        ComputeBuffer _argsBuffer;  // indirect draw args
        int _count;
        float _retry;

        void Start()
        {
            _bridge = new CaineBridge();
            TryOpen();
        }

        void TryOpen()
        {
            if (_bridge.Open())
            {
                _count = _bridge.NeuronCount;
                _cpu = new ActivityRecord[_count];
                _buffer = new ComputeBuffer(_count, 20); // sizeof(ActivityRecord)
                uint[] args = { pointMesh != null ? pointMesh.GetIndexCount(0) : 6u, (uint)_count, 0, 0, 0 };
                _argsBuffer = new ComputeBuffer(1, args.Length * sizeof(uint), ComputeBufferType.IndirectArguments);
                _argsBuffer.SetData(args);
                Debug.Log($"[Caine] visualizer ready: {_count} points");
            }
        }

        void Update()
        {
            if (!_bridge.IsOpen)
            {
                _retry -= Time.deltaTime;
                if (_retry <= 0f) { _retry = 1f; TryOpen(); }
                return;
            }

            _bridge.ReadFrame(_cpu);
            if (!_bridge.EngineAlive)
            {
                // engine gone → drop and wait for it to return
                Cleanup();
                _bridge = new CaineBridge();
                return;
            }

            _buffer.SetData(_cpu);
            pointMaterial.SetBuffer("_Neurons", _buffer);
            pointMaterial.SetFloat("_WorldScale", worldScale);
            pointMaterial.SetFloat("_PointSize", pointSize);

            Graphics.DrawMeshInstancedIndirect(
                pointMesh, 0, pointMaterial,
                new Bounds(Vector3.zero, Vector3.one * 10000f),
                _argsBuffer);
        }

        void Cleanup()
        {
            _buffer?.Release(); _argsBuffer?.Release();
            _buffer = null; _argsBuffer = null;
            _bridge?.Dispose();
        }

        void OnDisable() => Cleanup();
    }
}
