// Builds a standalone Windows player for the Caine scene, headless via
//   Unity -batchmode -quit -executeMethod Caine.CaineBuildPlayer.Build
// Output goes to <project>/Build/Caine.exe.

using System;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEngine;

namespace Caine
{
    public static class CaineBuildPlayer
    {
        const string ScenePath = "Assets/Caine/Scenes/Caine.unity";

        [MenuItem("Caine/Build Player")]
        public static void Build()
        {
            var opts = new BuildPlayerOptions
            {
                scenes = new[] { ScenePath },
                locationPathName = "Build/Caine.exe",
                target = BuildTarget.StandaloneWindows64,
                options = BuildOptions.Development,
            };

            BuildReport report = BuildPipeline.BuildPlayer(opts);
            BuildSummary s = report.summary;
            if (s.result == BuildResult.Succeeded)
                Debug.Log($"[buildplayer] done — {s.outputPath} ({s.totalSize} bytes)");
            else
                Debug.LogError($"[buildplayer] FAILED: result={s.result} errors={s.totalErrors}");
        }
    }
}
