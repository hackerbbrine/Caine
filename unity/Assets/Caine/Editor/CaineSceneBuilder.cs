// Builds the Caine demo scene from code so it can be assembled headless via
//   Unity -batchmode -quit -executeMethod Caine.CaineSceneBuilder.Build
// Floating-jaw body (Ringmaster), two eye cameras (binocular), a small world to
// see, a ball for Caine to look at, a walk-in player, and the neuron point-cloud
// visualizer — all wired to the engine bridge.
//
// Caine's eyes currently see only the "CaineSees" layer (the ball) against
// black: his visual brain was raised on a single bright target, and picking a
// target out of a cluttered scene (salience) is a later milestone.
//
// Loose physics props (two crates, a striped circus drum, a pedestal) sit near
// the player's start: walk into them to push them, E to pick up, left mouse to
// throw (CaineGrabber). They stay invisible to Caine unless
// PropsOnCaineSeesLayer is turned on.
//
// The arena (roadmap B4): glowing food that respawns around him (he eats one by
// holding it in the centre of his view, close, for ~1 s), a crackling electric
// hazard that hurts to near or face, and his interior (energy, pain, startle)
// sent to the engine as interoception (bridge v5). Food and hazard are kept OFF
// his eye layer by default — his vision takes any bright blob for the target —
// toggle with the Caine/Arena menu items or -caineFoodSeen / -caineHazardSeen.

using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace Caine
{
    public static class CaineSceneBuilder
    {
        const string ScenePath = "Assets/Caine/Scenes/Caine.unity";
        const string MatPath = "Assets/Caine/PointMat.mat";
        const string CrateTexPath = "Assets/Caine/CrateTex.asset";
        const string DrumTexPath = "Assets/Caine/DrumStripesTex.asset";

        /// <summary>
        /// Put the loose physics props on the "CaineSees" layer so Caine's eyes
        /// render them. Off for now: his vision treats any bright blob as the
        /// target, so props would confuse it until salience is in.
        /// </summary>
        public static bool PropsOnCaineSeesLayer = false;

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
            camGo.AddComponent<CainePlayer>();
            // a small body so walking into props shoves them, and hands to grab with
            var playerBody = camGo.AddComponent<Rigidbody>();
            playerBody.isKinematic = true;
            playerBody.useGravity = false;
            camGo.AddComponent<SphereCollider>().radius = 0.35f;
            camGo.AddComponent<CaineGrabber>();
            int seesLayer = EnsureLayer("CaineSees");

            // Floor
            var floor = GameObject.CreatePrimitive(PrimitiveType.Plane);
            floor.name = "Floor";
            floor.transform.localScale = new Vector3(5f, 1f, 5f);

            // World props — things to see and raycast against
            CreateProp("Prop_L", new Vector3(-6f, 1f, 6f), new Color(0.9f, 0.3f, 0.3f));
            CreateProp("Prop_R", new Vector3(6f, 1f, 6f), new Color(0.3f, 0.5f, 0.9f));
            CreateProp("Prop_C", new Vector3(0f, 1.5f, 12f), new Color(0.4f, 0.9f, 0.4f));
            CreateProp("Prop_F", new Vector3(-3f, 1f, 16f), new Color(0.9f, 0.8f, 0.3f));

            // Loose props to push, grab and throw — near the player's start,
            // behind Caine, out of the ball's wander.
            int propLayer = PropsOnCaineSeesLayer ? seesLayer : -1;
            var wood = new Color(0.62f, 0.42f, 0.22f);
            var woodDark = new Color(0.36f, 0.22f, 0.11f);
            var crateTex = SaveTex(CrateTexPath, 16, 16, (x, y) =>
                x < 2 || x > 13 || y < 2 || y > 13 || Mathf.Abs(x - y) <= 1
                    ? woodDark
                    : wood * (0.9f + 0.1f * ((y / 4) % 2)));
            var red = new Color(0.85f, 0.1f, 0.12f);
            var cream = new Color(0.95f, 0.92f, 0.85f);
            var drumTex = SaveTex(DrumTexPath, 8, 1, (x, y) => x % 2 == 0 ? red : cream);
            PhysicsProp("Crate_A", PrimitiveType.Cube, new Vector3(-2.5f, 0.5f, -6f),
                        Vector3.one, 3f, Color.white, crateTex, propLayer);
            PhysicsProp("Crate_B", PrimitiveType.Cube, new Vector3(-2.5f, 1.36f, -6f),
                        Vector3.one * 0.7f, 2f, Color.white, crateTex, propLayer)
                .transform.rotation = Quaternion.Euler(0f, 20f, 0f);
            PhysicsProp("CircusDrum", PrimitiveType.Cylinder, new Vector3(2.5f, 0.5f, -6f),
                        new Vector3(0.9f, 0.5f, 0.9f), 4f, Color.white, drumTex, propLayer);
            PhysicsProp("Pedestal", PrimitiveType.Cylinder, new Vector3(0f, 0.35f, -8.5f),
                        new Vector3(1f, 0.35f, 1f), 15f, new Color(0.85f, 0.7f, 0.3f), null, propLayer);

            // Caine — floating jaw with two eyes
            var caine = new GameObject("Caine");
            caine.transform.position = new Vector3(0f, 2.5f, 0f);
            var body = caine.AddComponent<Rigidbody>();
            body.useGravity = false;
            body.linearDamping = 1.5f;
            body.angularDamping = 2f;
            var motor = caine.AddComponent<CaineMotor>();
            motor.faceMotion = false; // the gaze owns the head's rotation
            var sense = caine.AddComponent<CaineSenseWriter>();
            sense.eyeMask = 1 << seesLayer;
            caine.AddComponent<CaineStatus>();
            var gaze = caine.AddComponent<CaineGaze>();

            var jaw = GameObject.CreatePrimitive(PrimitiveType.Cube);
            jaw.name = "Jaw";
            jaw.transform.SetParent(caine.transform, false);
            jaw.transform.localPosition = new Vector3(0f, -0.2f, 0f);
            jaw.transform.localScale = new Vector3(1.3f, 0.35f, 0.9f);

            var eyeL = MakeEye("EyeL_mesh", caine.transform, new Vector3(-0.35f, 0.25f, 0.2f));
            var eyeR = MakeEye("EyeR_mesh", caine.transform, new Vector3(0.35f, 0.25f, 0.2f));

            // His face shows what his neurons are doing (dopamine, fixation,
            // activity) and nothing else; neutral and still without an engine.
            var face = caine.AddComponent<CaineExpression>();
            face.jaw = jaw.transform;
            face.eyeL = eyeL.transform;
            face.eyeR = eyeR.transform;
            face.jawHinge = jaw.transform.localPosition +
                            new Vector3(0f, jaw.transform.localScale.y * 0.5f, -jaw.transform.localScale.z * 0.5f);

            // The eyes converge (toe in) on a point ~3.9 units ahead, as real eyes
            // verge on what they look at; a ball at 6 units then has the small
            // uncrossed disparity (+0.08 of the half field, right eye vs left) the
            // engine's visual brain was raised with.
            const float verge = 3.9f;
            float toe = Mathf.Atan2(0.35f, verge) * Mathf.Rad2Deg;
            sense.leftEye = MakeEyeCam("EyeCamL", caine.transform, new Vector3(-0.35f, 0.25f, 0.4f), toe);
            sense.rightEye = MakeEyeCam("EyeCamR", caine.transform, new Vector3(0.35f, 0.25f, 0.4f), -toe);
            motor.force = 12f;

            // The ball: bright, unlit, on the layer Caine's eyes see. Big enough to
            // cover ~3 of his 9 retina rows at 6 units, like the engine's target.
            var ball = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            ball.name = "Ball";
            ball.layer = seesLayer;
            ball.transform.localScale = Vector3.one * 2.2f;
            ball.transform.position = new Vector3(0f, 2.5f, 6f);
            var br = ball.GetComponent<Renderer>();
            br.sharedMaterial = new Material(Shader.Find("Unlit/Color")) { color = Color.white };
            var wander = ball.AddComponent<CaineTarget>();
            wander.around = caine.transform;
            wander.distance = 6f;
            gaze.eye = sense.leftEye;
            var mindPanel = caine.AddComponent<CaineMindPanel>();
            mindPanel.eye = sense.leftEye;
            gaze.target = ball.transform;

            BuildArena(caine, jaw, sense, seesLayer);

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

        // --- the arena (B4): food, a hazard, his interior ----------------------

        const string PrefFoodSeen = "Caine.Arena.FoodOnEyeLayer";
        const string PrefHazardSeen = "Caine.Arena.HazardOnEyeLayer";
        const string MenuFoodSeen = "Caine/Arena: Food Visible To Caine";
        const string MenuHazardSeen = "Caine/Arena: Hazard Visible To Caine";
        const int FoodCount = 6;

        /// Put food on Caine's eye layer (off by default: his vision treats any
        /// bright blob as the target until salience lands).
        public static bool FoodOnEyeLayer =>
            EditorPrefs.GetBool(PrefFoodSeen, false) || HasArg("-caineFoodSeen");
        /// Same for the hazard's arcs and disc.
        public static bool HazardOnEyeLayer =>
            EditorPrefs.GetBool(PrefHazardSeen, false) || HasArg("-caineHazardSeen");

        [MenuItem(MenuFoodSeen)]
        static void ToggleFoodSeen() => EditorPrefs.SetBool(PrefFoodSeen, !EditorPrefs.GetBool(PrefFoodSeen, false));
        [MenuItem(MenuFoodSeen, true)]
        static bool ToggleFoodSeenCheck() { Menu.SetChecked(MenuFoodSeen, EditorPrefs.GetBool(PrefFoodSeen, false)); return true; }
        [MenuItem(MenuHazardSeen)]
        static void ToggleHazardSeen() => EditorPrefs.SetBool(PrefHazardSeen, !EditorPrefs.GetBool(PrefHazardSeen, false));
        [MenuItem(MenuHazardSeen, true)]
        static bool ToggleHazardSeenCheck() { Menu.SetChecked(MenuHazardSeen, EditorPrefs.GetBool(PrefHazardSeen, false)); return true; }

        static bool HasArg(string a) => System.Array.IndexOf(System.Environment.GetCommandLineArgs(), a) >= 0;

        static void BuildArena(GameObject caine, GameObject jaw, CaineSenseWriter sense, int seesLayer)
        {
            var interior = caine.AddComponent<CaineInterior>();
            interior.bodyRenderer = jaw.GetComponent<Renderer>();
            jaw.GetComponent<Renderer>().sharedMaterial =
                new Material(jaw.GetComponent<Renderer>().sharedMaterial) { color = new Color(0.85f, 0.15f, 0.2f) };

            var eating = caine.AddComponent<CaineEating>();
            eating.leftEye = sense.leftEye;
            eating.rightEye = sense.rightEye;
            eating.interior = interior;
            eating.jaw = jaw.transform;

            // The hazard: off to his left-front, out of reach where he starts
            // (~5.8 units), close enough to face.
            var hz = new GameObject("Hazard_Electric");
            hz.transform.position = new Vector3(-5f, 0f, 3f);
            var disc = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
            disc.name = "ScorchedDisc";
            Object.DestroyImmediate(disc.GetComponent<Collider>());
            disc.transform.SetParent(hz.transform, false);
            disc.transform.localPosition = new Vector3(0f, 0.02f, 0f);
            disc.transform.localScale = new Vector3(3f, 0.02f, 3f); // radius 1.5
            disc.GetComponent<Renderer>().sharedMaterial =
                new Material(Shader.Find("Unlit/Color")) { color = new Color(0.08f, 0.12f, 0.3f) };
            var hazard = hz.AddComponent<CaineHazard>();
            hazard.victim = interior;
            hazard.eye = sense.leftEye;
            hazard.radius = 1.5f;
            if (HazardOnEyeLayer) { hz.layer = seesLayer; disc.layer = seesLayer; }

            // Food: small glowing fruit/candy, scattered around him at Play.
            var spawnerGo = new GameObject("Food");
            var spawner = spawnerGo.AddComponent<CaineFoodSpawner>();
            spawner.around = caine.transform;
            Color[] candy =
            {
                new Color(1f, 0.35f, 0.6f), new Color(1f, 0.6f, 0.15f), new Color(0.55f, 1f, 0.3f),
                new Color(0.3f, 0.9f, 1f), new Color(0.85f, 0.45f, 1f), new Color(1f, 0.9f, 0.3f),
            };
            for (int i = 0; i < FoodCount; i++)
            {
                float a = i * 2f * Mathf.PI / FoodCount;
                var pos = caine.transform.position + new Vector3(Mathf.Cos(a) * 4f, 0f, Mathf.Sin(a) * 4f);
                MakeFood("Food_" + i, spawnerGo.transform, pos, candy[i % candy.Length],
                         FoodOnEyeLayer ? seesLayer : 0);
            }
            Debug.Log($"[builder] arena: {FoodCount} food (on eye layer: {FoodOnEyeLayer}), " +
                      $"1 hazard (on eye layer: {HazardOnEyeLayer})");
        }

        static void MakeFood(string name, Transform parent, Vector3 pos, Color c, int layer)
        {
            var f = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            f.name = name;
            f.layer = layer;
            f.transform.SetParent(parent, false);
            f.transform.position = pos;
            f.transform.localScale = Vector3.one * 0.45f;
            f.GetComponent<SphereCollider>().isTrigger = true; // nothing bumps into it
            f.GetComponent<Renderer>().sharedMaterial = new Material(Shader.Find("Unlit/Color")) { color = c };
            // a little leaf/stem so it reads as fruit-candy, not a ball
            var leaf = GameObject.CreatePrimitive(PrimitiveType.Cube);
            leaf.name = "Leaf";
            leaf.layer = layer;
            Object.DestroyImmediate(leaf.GetComponent<Collider>());
            leaf.transform.SetParent(f.transform, false);
            leaf.transform.localPosition = new Vector3(0.15f, 0.55f, 0f);
            leaf.transform.localRotation = Quaternion.Euler(0f, 0f, 35f);
            leaf.transform.localScale = new Vector3(0.45f, 0.12f, 0.25f);
            leaf.GetComponent<Renderer>().sharedMaterial =
                new Material(Shader.Find("Unlit/Color")) { color = new Color(0.2f, 0.75f, 0.3f) };
            var glow = new GameObject("Glow");
            glow.transform.SetParent(f.transform, false);
            var l = glow.AddComponent<Light>();
            l.type = LightType.Point;
            l.color = c;
            l.range = 2.5f;
            l.intensity = 1.5f;
            f.AddComponent<CaineFood>();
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

        // A loose prop: dynamic rigidbody, smooth (interpolated) motion, and a
        // convex mesh collider for cylinders so they stand and roll like drums.
        static GameObject PhysicsProp(string name, PrimitiveType shape, Vector3 pos, Vector3 scale,
                                      float mass, Color c, Texture2D tex, int layer)
        {
            var go = GameObject.CreatePrimitive(shape);
            go.name = name;
            go.transform.position = pos;
            go.transform.localScale = scale;
            if (shape == PrimitiveType.Cylinder)
            {
                Object.DestroyImmediate(go.GetComponent<Collider>());
                var mc = go.AddComponent<MeshCollider>();
                mc.sharedMesh = go.GetComponent<MeshFilter>().sharedMesh;
                mc.convex = true;
            }
            var r = go.GetComponent<Renderer>();
            var m = new Material(r.sharedMaterial) { color = c };
            if (tex) m.mainTexture = tex;
            r.sharedMaterial = m;
            var rb = go.AddComponent<Rigidbody>();
            rb.mass = mass;
            rb.interpolation = RigidbodyInterpolation.Interpolate;
            rb.collisionDetectionMode = CollisionDetectionMode.ContinuousDynamic;
            if (layer >= 0) go.layer = layer;
            return go;
        }

        static Texture2D SaveTex(string path, int w, int h, System.Func<int, int, Color> px)
        {
            var t = new Texture2D(w, h, TextureFormat.RGBA32, false)
            {
                filterMode = FilterMode.Point,
                wrapMode = TextureWrapMode.Repeat,
            };
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                    t.SetPixel(x, y, px(x, y));
            t.Apply();
            AssetDatabase.CreateAsset(t, path);
            return t;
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

        // Add a named user layer to the project (TagManager) if it isn't there.
        static int EnsureLayer(string name)
        {
            var tm = new SerializedObject(AssetDatabase.LoadAllAssetsAtPath("ProjectSettings/TagManager.asset")[0]);
            var layers = tm.FindProperty("layers");
            for (int i = 8; i < layers.arraySize; i++)
                if (layers.GetArrayElementAtIndex(i).stringValue == name) return i;
            for (int i = 8; i < layers.arraySize; i++)
            {
                var p = layers.GetArrayElementAtIndex(i);
                if (string.IsNullOrEmpty(p.stringValue))
                {
                    p.stringValue = name;
                    tm.ApplyModifiedProperties();
                    return i;
                }
            }
            Debug.LogError("[builder] no free layer for " + name);
            return 0;
        }

        static Camera MakeEyeCam(string name, Transform parent, Vector3 lp, float yawDeg)
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent, false);
            go.transform.localPosition = lp;
            go.transform.localRotation = Quaternion.Euler(0f, yawDeg, 0f);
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
