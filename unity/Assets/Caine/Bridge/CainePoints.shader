// Built-in render pipeline, unlit instanced points colored by membrane potential.
// Reads the neuron buffer the engine streams over shared memory.
// NOTE: untested in Unity; for URP a ShaderGraph/HLSL port is needed.

Shader "Caine/Points"
{
    Properties { _PointSize ("Point Size", Float) = 0.05 }

    SubShader
    {
        Tags { "RenderType"="Opaque" }
        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma target 4.5
            #include "UnityCG.cginc"

            struct Neuron { float3 pos; float v; uint spike; };
            StructuredBuffer<Neuron> _Neurons;
            float _WorldScale;
            float _PointSize;

            struct v2f { float4 pos : SV_POSITION; float4 col : COLOR; };

            v2f vert(uint vid : SV_VertexID, uint iid : SV_InstanceID)
            {
                Neuron n = _Neurons[iid];

                // billboard quad corners
                float2 c = float2((vid == 1 || vid == 2 || vid == 4) ? 1 : -1,
                                  (vid == 2 || vid == 4 || vid == 5) ? 1 : -1);

                float3 world = n.pos * _WorldScale;
                float3 right = UNITY_MATRIX_V._m00_m01_m02;
                float3 up    = UNITY_MATRIX_V._m10_m11_m12;
                world += (right * c.x + up * c.y) * _PointSize;

                v2f o;
                o.pos = UnityObjectToClipPos(float4(world, 1));

                // color: resting dark blue → firing bright; spike = white flash
                float t = saturate((n.v + 70.0) / 100.0);
                float3 col = lerp(float3(0.05, 0.08, 0.25), float3(0.2, 0.9, 1.0), t);
                if (n.spike != 0) col = float3(1, 1, 1);
                o.col = float4(col, 1);
                return o;
            }

            fixed4 frag(v2f i) : SV_Target { return i.col; }
            ENDCG
        }
    }
}
