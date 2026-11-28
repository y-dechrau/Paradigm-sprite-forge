// Paradigm Sprite Forge - Unity helper (Editor only, never included in game builds).
//
// When a sprite from Paradigm Sprite Forge lands in this project, this script
// reads its ".spriteforge.json" file and builds everything Unity needs:
//   * characters: one Animation Clip per animation, an Animator Controller,
//     and a ready-to-use prefab (drag it into a scene and press Play);
//   * tilesets: a Tile asset per tile and, if the "2D Tilemap Extras" package
//     is installed, a Rule Tile that picks the right edge pieces as you paint.
// Re-sending an updated sprite updates the same assets in place, so anything
// already using them keeps working.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEngine;
using UnityEngine.Tilemaps;

namespace ParadigmSpriteForge.EditorTools
{
    class SpriteForgePostprocessor : AssetPostprocessor
    {
        static void OnPostprocessAllAssets(string[] imported, string[] deleted, string[] moved, string[] movedFrom)
        {
            foreach (var path in imported)
            {
                if (!path.EndsWith(".spriteforge.json", StringComparison.OrdinalIgnoreCase)) continue;
                var p = path;
                EditorApplication.delayCall += () => SpriteForgeBuilder.Build(p);
            }
        }
    }

    [Serializable] class AnimInfo { public string name; public int fps = 10; public bool loop = true; public string[] frames; }

    [Serializable]
    class Manifest
    {
        public int version;
        public string kind;
        public string name;
        public string texture;
        public string defaultAnimation;
        public AnimInfo[] animations;
        public string[] tileNames;
        public int[] tileMasks;
    }

    public static class SpriteForgeBuilder
    {
        [MenuItem("Tools/Paradigm Sprite Forge/Rebuild All Imported Sprites")]
        public static void RebuildAll()
        {
            foreach (var guid in AssetDatabase.FindAssets("t:TextAsset"))
            {
                var path = AssetDatabase.GUIDToAssetPath(guid);
                if (path.EndsWith(".spriteforge.json", StringComparison.OrdinalIgnoreCase)) Build(path);
            }
        }

        public static void Build(string manifestPath)
        {
            var m = JsonUtility.FromJson<Manifest>(File.ReadAllText(manifestPath));
            var dir = Path.GetDirectoryName(manifestPath).Replace('\\', '/');
            var texPath = dir + "/" + m.texture;
            var sprites = new Dictionary<string, Sprite>();
            foreach (var s in AssetDatabase.LoadAllAssetsAtPath(texPath).OfType<Sprite>()) sprites[s.name] = s;
            if (sprites.Count == 0)
            {
                Debug.LogWarning("Paradigm Sprite Forge: no sprites found in " + texPath + " yet.");
                return;
            }
            if (m.kind == "character" && m.animations != null && m.animations.Length > 0) BuildCharacter(m, dir, sprites);
            if (m.kind == "tileset") BuildTiles(m, dir, sprites);
            AssetDatabase.SaveAssets();
            Debug.Log("Paradigm Sprite Forge: imported " + m.name);
        }

        static void BuildCharacter(Manifest m, string dir, Dictionary<string, Sprite> sprites)
        {
            var animDir = dir + "/Animations";
            if (!AssetDatabase.IsValidFolder(animDir)) AssetDatabase.CreateFolder(dir, "Animations");
            var clips = new List<KeyValuePair<string, AnimationClip>>();
            foreach (var a in m.animations)
            {
                var frames = a.frames.Where(sprites.ContainsKey).Select(n => sprites[n]).ToArray();
                if (frames.Length == 0) continue;
                var clip = new AnimationClip { name = m.name + "_" + a.name, frameRate = a.fps };
                var binding = EditorCurveBinding.PPtrCurve("", typeof(SpriteRenderer), "m_Sprite");
                var keys = new List<ObjectReferenceKeyframe>();
                for (int i = 0; i < frames.Length; i++)
                    keys.Add(new ObjectReferenceKeyframe { time = i / (float)a.fps, value = frames[i] });
                // hold the last frame for its full length
                keys.Add(new ObjectReferenceKeyframe { time = frames.Length / (float)a.fps, value = frames[frames.Length - 1] });
                AnimationUtility.SetObjectReferenceCurve(clip, binding, keys.ToArray());
                var settings = AnimationUtility.GetAnimationClipSettings(clip);
                settings.loopTime = a.loop;
                AnimationUtility.SetAnimationClipSettings(clip, settings);

                var clipPath = animDir + "/" + m.name + "_" + a.name + ".anim";
                var existing = AssetDatabase.LoadAssetAtPath<AnimationClip>(clipPath);
                if (existing != null) { EditorUtility.CopySerialized(clip, existing); clips.Add(new KeyValuePair<string, AnimationClip>(a.name, existing)); }
                else { AssetDatabase.CreateAsset(clip, clipPath); clips.Add(new KeyValuePair<string, AnimationClip>(a.name, clip)); }
            }

            var ctrlPath = dir + "/" + m.name + ".controller";
            var ctrl = AssetDatabase.LoadAssetAtPath<AnimatorController>(ctrlPath);
            if (ctrl == null) ctrl = AnimatorController.CreateAnimatorControllerAtPath(ctrlPath);
            var sm = ctrl.layers[0].stateMachine;
            foreach (var pair in clips)
            {
                var stateName = pair.Key;
                var clip = pair.Value;
                var state = sm.states.Select(s => s.state).FirstOrDefault(s => s.name == stateName);
                if (state == null) state = sm.AddState(stateName);
                state.motion = clip;
                if (stateName == m.defaultAnimation) sm.defaultState = state;
            }
            EditorUtility.SetDirty(ctrl);

            var prefabPath = dir + "/" + m.name + ".prefab";
            if (AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath) == null)
            {
                var go = new GameObject(m.name);
                var sr = go.AddComponent<SpriteRenderer>();
                var first = m.animations.FirstOrDefault(a => a.name == m.defaultAnimation) ?? m.animations[0];
                if (first.frames.Length > 0 && sprites.ContainsKey(first.frames[0])) sr.sprite = sprites[first.frames[0]];
                go.AddComponent<Animator>().runtimeAnimatorController = ctrl;
                PrefabUtility.SaveAsPrefabAsset(go, prefabPath);
                UnityEngine.Object.DestroyImmediate(go);
            }
        }

        // Neighbour bits used by the tileset (same order as the Python side):
        // N, NE, E, SE, S, SW, W, NW  ->  Unity tilemap offsets (y points up).
        static readonly Vector3Int[] Offsets =
        {
            new Vector3Int(0, 1, 0), new Vector3Int(1, 1, 0), new Vector3Int(1, 0, 0), new Vector3Int(1, -1, 0),
            new Vector3Int(0, -1, 0), new Vector3Int(-1, -1, 0), new Vector3Int(-1, 0, 0), new Vector3Int(-1, 1, 0),
        };

        static void BuildTiles(Manifest m, string dir, Dictionary<string, Sprite> sprites)
        {
            var tileDir = dir + "/Tiles";
            if (!AssetDatabase.IsValidFolder(tileDir)) AssetDatabase.CreateFolder(dir, "Tiles");
            for (int i = 0; i < m.tileNames.Length; i++)
            {
                if (!sprites.TryGetValue(m.tileNames[i], out var sp)) continue;
                var path = tileDir + "/" + m.tileNames[i] + ".asset";
                var tile = AssetDatabase.LoadAssetAtPath<Tile>(path);
                if (tile == null) { tile = ScriptableObject.CreateInstance<Tile>(); tile.sprite = sp; AssetDatabase.CreateAsset(tile, path); }
                else { tile.sprite = sp; EditorUtility.SetDirty(tile); }
            }
            BuildRuleTile(m, dir, sprites);
        }

        // Uses reflection so this script still compiles when the optional
        // "2D Tilemap Extras" package (which provides Rule Tiles) is missing.
        static void BuildRuleTile(Manifest m, string dir, Dictionary<string, Sprite> sprites)
        {
            var ruleTileType = Type.GetType("UnityEngine.RuleTile, Unity.2D.Tilemap.Extras");
            if (ruleTileType == null)
            {
                Debug.Log("Paradigm Sprite Forge: install the '2D Tilemap Extras' package (Window > Package Manager) " +
                          "to get an automatic Rule Tile. Plain tiles were created in " + dir + "/Tiles.");
                return;
            }
            var path = dir + "/" + m.name + "_RuleTile.asset";
            var rt = AssetDatabase.LoadAssetAtPath(path, ruleTileType) as ScriptableObject;
            bool isNew = rt == null;
            if (isNew) rt = ScriptableObject.CreateInstance(ruleTileType);

            var ruleType = ruleTileType.GetNestedType("TilingRule");
            var rulesField = ruleTileType.GetField("m_TilingRules");
            var rules = (System.Collections.IList)Activator.CreateInstance(typeof(List<>).MakeGenericType(ruleType));
            Sprite full = null;
            for (int i = 0; i < m.tileNames.Length && i < m.tileMasks.Length; i++)
            {
                int mask = m.tileMasks[i];
                if (mask < 0 || !sprites.TryGetValue(m.tileNames[i], out var sp)) continue;
                if (mask == 255) full = sp;
                var rule = Activator.CreateInstance(ruleType);
                var positions = new List<Vector3Int>();
                var neighbours = new List<int>();
                for (int b = 0; b < 8; b++)
                {
                    bool diagonal = (b % 2) == 1;
                    if (diagonal)
                    {
                        int before = (b + 7) % 8, after = (b + 1) % 8;
                        bool both = ((mask >> before) & 1) == 1 && ((mask >> after) & 1) == 1;
                        if (!both) continue; // corner doesn't matter here
                    }
                    positions.Add(Offsets[b]);
                    neighbours.Add(((mask >> b) & 1) == 1 ? 1 : 2); // 1 = This, 2 = Not This
                }
                ruleType.GetField("m_Sprites").SetValue(rule, new[] { sp });
                ruleType.GetField("m_NeighborPositions").SetValue(rule, positions);
                ruleType.GetField("m_Neighbors").SetValue(rule, neighbours);
                rules.Add(rule);
            }
            rulesField.SetValue(rt, rules);
            var def = ruleTileType.GetField("m_DefaultSprite");
            if (def != null && full != null) def.SetValue(rt, full);
            if (isNew) AssetDatabase.CreateAsset(rt, path); else EditorUtility.SetDirty(rt);
        }
    }
}
