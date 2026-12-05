// Builds the Caine demo scene from code so it can be assembled headless via
//   Unity -batchmode -quit -executeMethod Caine.CaineSceneBuilder.Build
// Floating-jaw body (Ringmaster), two eye cameras (binocular), a small world to
// see, and the neuron point-cloud visualizer — all wired to the engine bridge.

using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace Caine
{
    public static class CaineSceneBuilder
    {
        const string ScenePath = "Assets/Caine/Scenes/Caine.unity";
        const string MatPath = "Assets/Caine/PointMat.mat";

        [MenuItem("Caine/Build Scene")]
        public static void Build()
        {
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

            // Light
            var lightGo = new GameObject("Sun");
            var light = lightGo.AddComponent<Light>();
            light.type = LightType.Directional;
            light.intensity = 1.1f;
            lightGo.transform.rotation = Quaternion.Euler(50f, -30f, 0f);

            // Main camera (the window view)
            var camGo = new GameObject("Main Camera");
            camGo.tag = "MainCamera";
            var cam = camGo.AddComponent<Camera>();
            camGo.AddComponent<AudioListener>();
            cam.transform.position = new Vector3(0f, 6f, -12f);
            cam.transform.rotation = Quaternion.Euler(20f, 0f, 0f);
            cam.backgroundColor = new Color(0.02f, 0.02f, 0.05f);
            cam.clearFlags = CameraClearFlags.SolidColor;

            // Floor
            var floor = GameObject.CreatePrimitive(PrimitiveType.Plane);
            floor.name = "Floor";
            floor.transform.localScale = new Vector3(5f, 1f, 5f);

            // World props — things to see and raycast against
            CreateProp("Prop_L", new Vector3(-6f, 1f, 6f), new Color(0.9f, 0.3f, 0.3f));
            CreateProp("Prop_R", new Vector3(6f, 1f, 6f), new Color(0.3f, 0.5f, 0.9f));
            CreateProp("Prop_C", new Vector3(0f, 1.5f, 12f), new Color(0.4f, 0.9f, 0.4f));
            CreateProp("Prop_F", new Vector3(-3f, 1f, 16f), new Color(0.9f, 0.8f, 0.3f));

            // Caine — floating jaw with two eyes
            var caine = new GameObject("Caine");
            caine.transform.position = new Vector3(0f, 2.5f, 0f);
            var body = caine.AddComponent<Rigidbody>();
            body.useGravity = false;
            body.linearDamping = 1.5f;
            body.angularDamping = 2f;
            var motor = caine.AddComponent<CaineMotor>();
            var sense = caine.AddComponent<CaineSenseWriter>();
            caine.AddComponent<CaineStatus>();

            var jaw = GameObject.CreatePrimitive(PrimitiveType.Cube);
            jaw.name = "Jaw";
            jaw.transform.SetParent(caine.transform, false);
            jaw.transform.localPosition = new Vector3(0f, -0.2f, 0f);
            jaw.transform.localScale = new Vector3(1.3f, 0.35f, 0.9f);

            var eyeL = MakeEye("EyeL_mesh", caine.transform, new Vector3(-0.35f, 0.25f, 0.2f));
            var eyeR = MakeEye("EyeR_mesh", caine.transform, new Vector3(0.35f, 0.25f, 0.2f));

            sense.leftEye = MakeEyeCam("EyeCamL", caine.transform, new Vector3(-0.35f, 0.25f, 0.4f));
            sense.rightEye = MakeEyeCam("EyeCamR", caine.transform, new Vector3(0.35f, 0.25f, 0.4f));
            motor.force = 12f;

            // Neuron visualizer
            var mat = new Material(Shader.Find("Caine/Points"));
            AssetDatabase.CreateAsset(mat, MatPath);
            var quad = QuadMesh();
            var neurons = new GameObject("Neurons");
            neurons.transform.position = new Vector3(0f, 5f, -4f);
            var viz = neurons.AddComponent<CaineVisualizer>();
            viz.pointMesh = quad;
            viz.pointMaterial = mat;
            viz.worldScale = 0.08f;
            viz.pointSize = 0.04f;

            EditorSceneManager.MarkSceneDirty(scene);
            bool ok = EditorSceneManager.SaveScene(scene, ScenePath);
            EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(ScenePath, true) };
            AssetDatabase.SaveAssets();
            Debug.Log(ok
                ? "[builder] done — saved " + ScenePath
                : "[builder] FAILED to save scene");
        }

        static void CreateProp(string name, Vector3 pos, Color c)
        {
            var go = GameObject.CreatePrimitive(PrimitiveType.Cube);
            go.name = name;
            go.transform.position = pos;
            go.transform.localScale = Vector3.one * 2f;
            var r = go.GetComponent<Renderer>();
            r.sharedMaterial = new Material(r.sharedMaterial) { color = c };
        }

        static GameObject MakeEye(string name, Transform parent, Vector3 lp)
        {
            var e = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            e.name = name;
            e.transform.SetParent(parent, false);
            e.transform.localPosition = lp;
            e.transform.localScale = Vector3.one * 0.3f;
            return e;
        }

        static Camera MakeEyeCam(string name, Transform parent, Vector3 lp)
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent, false);
            go.transform.localPosition = lp;
            go.transform.localRotation = Quaternion.identity;
            var c = go.AddComponent<Camera>();
            c.fieldOfView = 70f;
            c.nearClipPlane = 0.1f;
            c.farClipPlane = 60f;
            c.enabled = false; // rendered manually by CaineSenseWriter
            c.backgroundColor = Color.black;
            c.clearFlags = CameraClearFlags.SolidColor;
            return c;
        }

        static Mesh QuadMesh()
        {
            var go = GameObject.CreatePrimitive(PrimitiveType.Quad);
            var mesh = go.GetComponent<MeshFilter>().sharedMesh;
            Object.DestroyImmediate(go);
            return mesh;
        }
    }
}
