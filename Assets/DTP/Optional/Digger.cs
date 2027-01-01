using UnityEngine;
using UnityEngine.EventSystems;

namespace slash_DTP
{
    /// <summary>
    /// Demo digger that bridges <see cref="InputManager"/> input to
    /// <see cref="DestructibleTerrain.DigAcrossTerrains"/>. Attach to any GameObject
    /// in the scene.
    ///
    /// Behaviour:
    ///   - Only digs while the terrain's <see cref="DestructibleTerrain.canDig"/>
    ///     is enabled.
    ///   - While the pointer is held (touch or left mouse), erases a circle at
    ///     the pointer's world-space position using the terrain's configured
    ///     <see cref="DestructibleTerrain.eraseRadius"/>.
    ///   - Skips digs while the pointer hasn't moved more than
    ///     <see cref="moveThreshold"/> world units since the last successful
    ///     dig — avoids wasted EraseCircle calls when the user is holding still.
    ///   - Suppresses digs while the pointer is over a raycast-blocking UI
    ///     element so HUD buttons / panels remain interactable.
    ///
    /// Hot-swap friendly: assign different terrains / cameras at runtime by
    /// setting the public fields. Both auto-resolve at Start if left blank.
    /// </summary>
    public sealed class Digger : MonoBehaviour
    {
        [Tooltip("Terrain to dig. Auto-resolves to the first DestructibleTerrain in the scene if null.")]
        public DestructibleTerrain terrain;

        [Tooltip("Camera used for screen-to-world projection. Auto-resolves to Camera.main if null.")]
        public Camera cam;

        [Tooltip("If true, digs continuously while the pointer is held. " +
                 "If false, digs once per press (tap-to-dig).")]
        public bool continuous = true;

        [Tooltip("Fill gaps between pointer samples during a continuous dig.")]
        public bool interpolateDig = true;

        [Tooltip("Spacing as a fraction of the brush radius. Smaller values smooth the cut at the cost of more erases.")]
        [Range(0.05f, 1f)] public float stampSpacing = 0.5f;

        [Tooltip("Limit erases per frame. Very fast swipes widen intermediate stamps to stay connected.")]
        [Range(2, 128)] public int maxStampsPerFrame = 24;

        [Tooltip("Min world-space distance the pointer must move between successive " +
                 "digs in continuous mode. Prevents thrash when holding still.")]
        [Min(0f)]
        public float moveThreshold = 0.1f;

        [Tooltip("If true, suppresses digs when the pointer is over a UI element.")]
        public bool ignoreOverUI = true;

        Vector2 _lastDigPos;
        bool _hasLastPoint;
        float _strokeRadius;

        void OnDisable() => _hasLastPoint = false;

        void Start()
        {
            if (cam == null) cam = Camera.main;
            if (terrain == null) terrain = FindAnyObjectByType<DestructibleTerrain>();
        }

        void Update()
        {
            var input = InputManager.Instance;
            if (cam == null || input == null ||
                !(continuous ? input.PointerHeld : input.PointerPressed) ||
                (ignoreOverUI && IsPointerOverUI()))
            {
                _hasLastPoint = false;
                return;
            }

            if (!continuous || input.PointerPressed) _hasLastPoint = false;
            Vector2 world2D = input.PointerWorldPosition(cam);
            if (_hasLastPoint && (world2D - _lastDigPos).sqrMagnitude < moveThreshold * moveThreshold)
                return;

            // Pick a brush size once. A collider change or a gap in the cut
            // must not restart interpolation or redirect the stroke.
            if (!_hasLastPoint)
            {
                var source = InputManager.TerrainUnderPointer(world2D);
                if (source == null) source = terrain;
                if (source == null) return;
                _strokeRadius = source.eraseRadius;
            }

            Vector2 from = _hasLastPoint && interpolateDig ? _lastDigPos : world2D;
            DestructibleTerrain.DigAcrossTerrains(from, world2D, _strokeRadius, stampSpacing, maxStampsPerFrame);
            _lastDigPos = world2D;
            _hasLastPoint = continuous;
        }

        static bool IsPointerOverUI()
        {
            if (EventSystem.current == null) return false;
            return EventSystem.current.IsPointerOverGameObject();
        }
    }
}
