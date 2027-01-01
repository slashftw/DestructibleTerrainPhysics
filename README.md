# DestructibleTerrainPhysics

DTP is a sprite deformation system with physics built for Unity 2D, highly customisable script parameters, works with any sprite or texture.

![Digging and detaching pieces on a large terrain](docs/DTP_Showcase1.gif)

*Terrain digging on a 7040 × 4608 uncompressed texture (@123.8 MB).*

## Quick start

![Creating a demo terrain in Unity](docs/DTP_TutorialClip0.gif)

**In an existing Project** :

- Import the **.unitypackage** file in your project.
- Select the core script i.e., DestructibleTerrain.cs, then hit Import.

*Use the **EraseCircle(worldPosition, eraseRadius)** API for the dig operations.*

*Erases are **queued and batched** once per frame (BFS detection and collider/visual rebuilds run once per frame regardless of how many calls you make, though they may span across multiple frames), so you can call it freely.*

*For pointer-driven digging, `InputManager` gives you the world-space position and the terrain under the cursor / touch, so you call the API directly **without** the `Digger` gameobject.*

**In a New Project** :

- Do the same and Choose the optional items if you want to run a test.
- Right Click on the hierarchy > 2D Object > Destructible Terrain.

*This will create a demo 4k texture and a Digger gameobject which bridges the Inputs to the EraseCircle(worldPosition, eraseRadius) API from the DestructibleTerrain.cs script.*

**See the [DTP API reference](docs/DTP-API.md) for terrain methods, configs, and input helpers.**

**Notes** :

- The core script is called [DestructibleTerrain.cs](Assets/DTP/DestructibleTerrain.cs).
- Change the terrain by simply drag n' dropping the desired sprite / image onto the SpriteRenderer component of the Destructible Terrain gameobject.
- If the whole Texture falls upon interaction then make sure to adjust the variable `Max Physics Pixels` or the `Anchors`, the default values are set for a 4096x4096 @ 64MB uncompressed texture, so make sure to play around with them.
- Pointer digging should work in both the Game view and the Simulator view, if it doesn't then try changing the settings on **Window > Analysis > Input Debugger then Options > Simulate Touch input from Mouse or Pen**.
- You can assign your own Particle System asset for the debri particles.

## Requirements

- Unity 6 + | Developed with Unity 6000.4.6f1 and 6000.7x
- **URP (2D)**.
- Packages (installed by default in the URP 2D template): `com.unity.inputsystem`, `com.unity.burst`, `com.unity.collections`, `com.unity.mathematics`.


## Support

**Leave a [⭐](https://github.com/slashftw/DestructibleTerrainPhysics) if you found it helpful !**
Feel free to use the system in your games. Attribution welcomed !

If this project has been useful to you, consider [supporting](https://ko-fi.com/harshkarma) its development.

And if you want a more performant, structured and more production capable asset, with built-in features like *Fracture*, *Impact* and *Melting physics*, then consider the [Unity Asset Store version of DTP](https://assetstore.unity.com/packages/tools/sprite-management/dtp-destructible-terrain-physics-432856).

## License

MIT [LICENSE](LICENSE).