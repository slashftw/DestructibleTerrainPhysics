using UnityEngine;

namespace slash_DTP
{
    // Resolution-aware settings preset. The values below are the 1080p baseline; when
    // applied to a terrain (DestructibleTerrain.ApplyPreset) the resolution-dependent
    // ones auto-scale to that terrain's texture size. Same-world model: a higher-res
    // texture is a sharper version of the SAME terrain, so per-pixel mass/gravity scale
    // DOWN with area and pixel-count limits scale UP — physics + real sizes stay constant.
    [CreateAssetMenu(menuName = "DTP/Terrain Preset", fileName = "DTP_Preset_1080p")]
    public class TerrainPreset : TerrainPresetBase { }
}
