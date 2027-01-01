# DestructibleTerrainPhysics v1.0.0 API

The terrain and input types live in the `slash_DTP` namespace. This reference covers the public open-source scripts.

## Terrain methods and properties

| Member | Behavior |
| --- | --- |
| `void EraseCircle(Vector2 worldPos, float radius)` | Queue one circular erase on this terrain. Use world coordinates and a radius in world units. A piece awaiting weld cleanup forwards the erase to its weld target. |
| `void ContinueDig(Vector2 from, Vector2 to, float radius, float stampSpacing = 0.5f, int maxStamps = 24)` | Extend a stroke on this terrain. Start with `EraseCircle` and pass the previous and current world positions on each update. |
| `static void DigAcrossTerrains(Vector2 from, Vector2 to, float radius, float stampSpacing = 0.5f, int maxStamps = 24)` | Sweep all intersecting active diggable terrain, including detached pieces. Pass the same point twice for a tap or the first stamp. |
| `void ApplyPreset(TerrainPresetBase p)` | Copy preset settings and scale resolution-dependent values. Configure the preset before terrain initialization so grid and buffer allocations use the intended values. |
| `bool IsMainland { get; }` | Indicates whether this instance is mainland terrain. |

Erase requests are queued. Sprite and collider changes are processed later. Stroke spacing is a fraction of the brush radius, and the stamp cap applies per terrain per call. Fast strokes can widen intermediate stamps to keep the cut continuous.

For a projectile hit, resolve the terrain from the collider and queue the erase at the impact point.

```csharp
using UnityEngine;
using slash_DTP;

public static class TerrainHit
{
    public static void Carve(RaycastHit2D hit, float radius)
    {
        if (hit.collider != null &&
            hit.collider.TryGetComponent(out ChunkRef chunk) &&
            chunk.owner != null && chunk.owner.canDig)
        {
            chunk.owner.EraseCircle(hit.point, radius);
        }
    }
}
```

The public version exposes no dedicated explosion, terrain fill, weld command, or destruction event. An area hit can use `DigAcrossTerrains(center, center, radius)` for carving. Impact welding is controlled by settings and physics contacts.

## Terrain settings

These are public fields on `DestructibleTerrain`. Set layout and texture options before initialization.

| Group | Fields |
| --- | --- |
| Preset and texture | `preset`, `textureSettings` |
| Collider layout | `chunkSize`, `alphaThreshold`, `simplifyTolerance`, `mainlandSimplifyTolerance`, `adaptiveChunkSimplification`, `minContourAreaPxSqr` |
| Carving and anchoring | `eraseRadius`, `canDig`, `maxPhysicsPixels`, `anchorToSideBorders`, `anchorWholeBody`, `groundAnchorY` |
| Effects | `aftermathColor`, `aftermathThickness`, `debrisParticles`, `enableDebrisParticles`, `enableGhostSweep` |
| Detached physics | `chunkInterpolation`, `massPerPixel`, `gravityPerPixel`, `minChunkGravity`, `maxChunkGravity`, `enableIslandFalling`, `debounceIslandDetection`, `destroyOffscreenChunks`, `minimumPhysicsPixels`, `sleepIdleSeconds`, `sleepWakeRadius` |
| Impact welding | `enableImpactWelding`, `minMergeVelocity`, `minEmbedVelocity`, `embedMultiplier`, `maxEmbedPixels`, `mergeDuration`, `maxMergeAngle`, `smashVelocity` |
| Rebuild and upload budgets | `visualChunkSize`, `maxRebuildsPerFrame`, `rebuildBudgetMs`, `maxVisualsPerFrame`, `visualsBudgetMs` |

`chunkInterpolation` uses Unity's `RigidbodyInterpolation2D` enum. Choose `None` (default), `Interpolate`, or `Extrapolate`. Set it before cutting, for example `terrain.chunkInterpolation = RigidbodyInterpolation2D.Interpolate;`. Each piece copies its parent's setting at separation and applies it when physics activates.

`DestructibleTerrain.TextureSettings` exposes `pixelsPerUnit`, `filterMode`, `wrapMode`, `anisoLevel`, `maxResolution`, and `autoFixImportSettings`. Import repair runs in the Unity Editor.

The core script works on its own. Include `Optional/TerrainPreset.cs` to create or use preset assets. `TerrainPreset` inherits from `TerrainPresetBase` and is a ScriptableObject created through **Assets → Create → DTP → Terrain Preset**. It exposes `referenceResolution` and the terrain settings above except `preset`, `textureSettings`, `adaptiveChunkSimplification`, `chunkInterpolation`, `debrisParticles`, and `debounceIslandDetection`.

## Optional input and demo APIs

| Member | Behavior |
| --- | --- |
| `InputManager.Instance` | Singleton instance, automatically created after scene load when needed. |
| `InputManager.PointerPosition` | Screen-space pointer position. |
| `InputManager.PointerPressed` | Whether the pointer was pressed this frame. |
| `InputManager.PointerHeld` | Whether the pointer is held. |
| `Vector2 InputManager.PointerWorldPosition(Camera cam)` | Convert the pointer position for an orthographic camera looking at the Z = 0 plane. |
| `static DestructibleTerrain InputManager.TerrainUnderPointer(Vector2 world2D, DestructibleTerrain fallback = null)` | Use a 2D point overlap. Return the hit collider's `ChunkRef.owner` when available, otherwise return the fallback. |
| `Digger` | Demo input component with fields `terrain`, `cam`, `continuous`, `interpolateDig`, `stampSpacing`, `maxStampsPerFrame`, `moveThreshold`, and `ignoreOverUI`. |

## Public implementation fields

- `ChunkRef.owner` identifies the terrain that owns a collider cell.
- `DestructibleTerrain.spriteRend`, `rb`, `isMerging`, `currentSolidPixels`, and `config` are publicly visible runtime fields. Treat them as engine-managed state. In particular, `currentSolidPixels` starts at `-1` before initialization and should not be used as an authoritative live count for the mainland.
- `DestructibleTerrain.TerrainConfig` carries settings into detached pieces. Its fields are `chunkSize`, `maxPhysicsPixels`, `minimumPhysicsPixels`, `alphaThreshold`, `simplifyTolerance`, `eraseRadius`, `massPerPixel`, `gravityPerPixel`, `minChunkGravity`, `maxChunkGravity`, `minMergeVelocity`, `minEmbedVelocity`, `embedMultiplier`, `mergeDuration`, `maxMergeAngle`, `smashVelocity`, `groundAnchorY`, `maxEmbedPixels`, `aftermathThickness`, `aftermathColor`, `canDig`, `anchorToSideBorders`, `anchorWholeBody`, `enableDebrisParticles`, `enableIslandFalling`, `enableImpactWelding`, and `destroyOffscreenChunks`.
- `GameManager`, `FpsCounter`, and `SpriteRendererAutoFix` are demo and editor components. They do not provide terrain operations.
