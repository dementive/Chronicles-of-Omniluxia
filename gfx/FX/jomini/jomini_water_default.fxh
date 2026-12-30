Includes = {
	"cw/heightmap.fxh"
	"cw/utility.fxh"
	"cw/camera.fxh"
	"jomini/jomini_fog.fxh"
	"jomini/jomini_lighting.fxh"
	"jomini/jomini_water.fxh"
}

Code
[[
	#ifndef JOMINIWATER_MapSize
		#define JOMINIWATER_MapSize MapSize
	#endif
	
	#ifndef JOMINIWATER_BorderLerpSize
		#define JOMINIWATER_BorderLerpSize 0.008
	#endif
]]

VertexShader =
{
	MainCode JominiWaterVertexShader
	{
		Input = "VS_INPUT_WATER"
		Output = "VS_OUTPUT_WATER"
		Code
		[[
			PDX_MAIN
			{
				VS_OUTPUT_WATER VertexOut;
				VertexOut.WorldSpacePos = float3( Input.Position.x, WaterHeight, Input.Position.y );
				
				#ifdef JOMINIWATER_BORDER_LERP
					VertexOut.WorldSpacePos.x = JOMINIWATER_MapSize.x + Input.Position.x * JOMINIWATER_BorderLerpSize;
				#endif
				
				VertexOut.Position = FixProjectionAndMul( ViewProjectionMatrix, float4( VertexOut.WorldSpacePos.xyz, 1.0 ) );
				
				VertexOut.UV01 = float2( VertexOut.WorldSpacePos.x / JOMINIWATER_MapSize.x, 1.0 - VertexOut.WorldSpacePos.z / JOMINIWATER_MapSize.y );
				
				return VertexOut;
			}
		]]
	}
}

PixelShader =
{	
	TextureSampler WaterColorTexture
	{
		Ref = JominiWaterTexture0
		MagFilter = "Linear"
		MinFilter = "Linear"
		MipFilter = "Linear"
		SampleModeU = "Wrap"
		SampleModeV = "Wrap"
	}
	TextureSampler AmbientNormalTexture
	{
		Ref = JominiWaterTexture1
		MagFilter = "Linear"
		MinFilter = "Linear"
		MipFilter = "Linear"
		SampleModeU = "Wrap"
		SampleModeV = "Wrap"
	}
	TextureSampler FlowMapTexture
	{
		Ref = JominiWaterTexture2
		MagFilter = "Linear"
		MinFilter = "Linear"
		MipFilter = "Linear"
		SampleModeU = "Wrap"
		SampleModeV = "Wrap"
	}
	TextureSampler FlowNormalTexture
	{
		Ref = JominiWaterTexture3
		MagFilter = "Linear"
		MinFilter = "Linear"
		MipFilter = "Linear"
		SampleModeU = "Wrap"
		SampleModeV = "Wrap"
	}
	TextureSampler ReflectionCubeMap
	{
		Ref = JominiWaterTexture4
		MagFilter = "Linear"
		MinFilter = "Linear"
		MipFilter = "Linear"
		SampleModeU = "Wrap"
		SampleModeV = "Wrap"
		Type = "Cube"
	}
	TextureSampler FoamTexture
	{
		Ref = JominiWaterTexture5
		MagFilter = "Linear"
		MinFilter = "Linear"
		MipFilter = "Linear"
		SampleModeU = "Wrap"
		SampleModeV = "Wrap"
	}
	TextureSampler FoamRampTexture
	{
		Ref = JominiWaterTexture6
		MagFilter = "Linear"
		MinFilter = "Linear"
		MipFilter = "Linear"
		SampleModeU = "Clamp"
		SampleModeV = "Clamp"
	}
	TextureSampler FoamMapTexture
	{
		Ref = JominiWaterTexture7
		MagFilter = "Linear"
		MinFilter = "Linear"
		MipFilter = "Linear"
		SampleModeU = "Wrap"
		SampleModeV = "Wrap"
	}
	TextureSampler FoamNoiseTexture
	{
		Ref = JominiWaterTexture8
		MagFilter = "Linear"
		MinFilter = "Linear"
		MipFilter = "Linear"
		SampleModeU = "Wrap"
		SampleModeV = "Wrap"
	}
	
	TextureSampler RefractionTexture
	{
		Ref = JominiRefraction
		MagFilter = "Linear"
		MinFilter = "Linear"
		MipFilter = "Linear"
		SampleModeU = "Clamp"
		SampleModeV = "Clamp"
	}

	Code
	[[
		#ifndef JOMINIWATER_GlobalTime
			#define JOMINIWATER_GlobalTime GlobalTime
		#endif

		float CalcSnakeIslesMask( float2 WorldPosXZ )
		{
			#ifdef OMNI_BLACK_WATER
				return 0.0;
			#else
				// Fast bounding box reject outside the Snake Isles archipelago
				if ( WorldPosXZ.x < 1500.0 || WorldPosXZ.x > 2360.0 || WorldPosXZ.y < 2000.0 || WorldPosXZ.y > 2740.0 )
				{
					return 0.0;
				}
				float2 d = ( WorldPosXZ - float2( 1920.0, 2380.0 ) ) / float2( 345.0, 295.0 );
				float warp = 0.09 * sin( WorldPosXZ.x * 0.011 + WorldPosXZ.y * 0.008 )
						   + 0.06 * cos( WorldPosXZ.x * 0.018 - WorldPosXZ.y * 0.014 )
						   + 0.04 * sin( WorldPosXZ.x * 0.029 + WorldPosXZ.y * 0.025 );
				float r = length( d ) + warp;
				return 1.0 - smoothstep( 0.62, 1.08, r );
			#endif
		}

		float CalcShallowEllipse( float2 WorldPosXZ, float2 CenterXZ, float2 RadiusXZ, float Strength )
		{
			float2 d = ( WorldPosXZ - CenterXZ ) / RadiusXZ;
			float r = length( d );
			return ( 1.0 - smoothstep( 0.55, 1.05, r ) ) * Strength;
		}

		float CalcWorldShallowsMask( float2 WorldPosXZ )
		{
			#ifdef OMNI_BLACK_WATER
				return 0.0;
			#else
				float m = 0.0;

				// 1. Old World West & Center
				if ( WorldPosXZ.x >= 500.0 && WorldPosXZ.x <= 3300.0 && WorldPosXZ.y >= 1150.0 && WorldPosXZ.y <= 3450.0 )
				{
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 2840.0, 2008.0 ), float2( 340.0, 200.0 ), 0.90 ) ); // Eagelia / Werhenland Gulf
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 2420.0, 2116.0 ), float2( 360.0, 190.0 ), 0.88 ) ); // Intergealian Isles
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 1512.0, 1956.0 ), float2( 220.0, 270.0 ), 0.88 ) ); // Rohevia-Wegalia Bay
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 1360.0, 2236.0 ), float2( 280.0, 200.0 ), 0.90 ) ); // Balaria Remun / Rendun
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 1368.0, 2476.0 ), float2( 190.0, 175.0 ), 0.95 ) ); // Clover cluster south of Arteon
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2(  960.0, 2328.0 ), float2( 220.0, 220.0 ), 0.95 ) ); // Aganum Ring
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 1072.0, 1796.0 ), float2( 205.0, 190.0 ), 0.85 ) ); // Rohevia-Vetalia Cove
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 1260.0, 3208.0 ), float2( 190.0, 150.0 ), 0.75 ) ); // Arteon-Horteon Mouth
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2(  740.0, 3168.0 ), float2( 190.0, 165.0 ), 0.72 ) ); // Far NW Arteon cluster
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 1712.0, 2848.0 ), float2( 160.0, 290.0 ), 0.78 ) ); // Arteon-Eptelon Strait
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 1872.0, 1556.0 ), float2( 190.0, 340.0 ), 0.75 ) ); // Eteradica-Wegalia Strait

					// Keep volcanic Dissolved Island in deep water
					float dissolvedCut = CalcShallowEllipse( WorldPosXZ, float2( 2500.0, 2528.0 ), float2( 220.0, 180.0 ), 1.0 );
					m *= ( 1.0 - dissolvedCut );
				}

				// 2. Old World East Atolls & Ashkarun Isles
				if ( WorldPosXZ.x >= 3900.0 && WorldPosXZ.x <= 5750.0 && WorldPosXZ.y >= 650.0 && WorldPosXZ.y <= 2700.0 )
				{
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 4220.0, 1596.0 ), float2( 220.0, 320.0 ), 1.00 ) ); // Eastern Crescent Atolls (north)
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 4440.0,  956.0 ), float2( 280.0, 240.0 ), 1.00 ) ); // Eastern Crescent Atolls (south)
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 5300.0, 2316.0 ), float2( 320.0, 280.0 ), 0.95 ) ); // Ashkarun Isles
				}

				// 3. New World (Hebreaden, Dawostir-Gurin, Inner Seas, Far East Barrier Reef)
				if ( WorldPosXZ.x >= 5600.0 && WorldPosXZ.x <= 8192.0 && WorldPosXZ.y >= 750.0 && WorldPosXZ.y <= 3150.0 )
				{
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 6140.0, 1396.0 ), float2( 440.0, 360.0 ), 1.00 ) ); // Hebreaden Archipelago
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 6020.0, 1716.0 ), float2( 240.0, 240.0 ), 1.00 ) ); // Hebreaden north arm
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 6540.0, 1136.0 ), float2( 320.0, 280.0 ), 0.95 ) ); // Wiishmshoo
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 7060.0, 1556.0 ), float2( 360.0, 380.0 ), 1.00 ) ); // Dawostir-Gurin Basin
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 7280.0, 1116.0 ), float2( 300.0, 240.0 ), 0.95 ) ); // Gurin-Ousri Strait
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 6820.0, 1156.0 ), float2( 240.0, 240.0 ), 0.95 ) ); // West Gurin
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 6360.0, 2696.0 ), float2( 320.0, 300.0 ), 0.85 ) ); // Cwmderi/Grimwold Inner Sea
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 6560.0, 2316.0 ), float2( 330.0, 240.0 ), 0.85 ) ); // Tynwyllt/Dobrovia Bay
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 6140.0, 2196.0 ), float2( 280.0, 220.0 ), 0.85 ) ); // Caerthon south bay
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 8020.0, 1956.0 ), float2( 240.0, 360.0 ), 1.00 ) ); // Far East Reef (Valentis)
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 7900.0, 1556.0 ), float2( 250.0, 320.0 ), 1.00 ) ); // Far East Reef (Aurelian)
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 7820.0, 1156.0 ), float2( 230.0, 280.0 ), 0.95 ) ); // Far East Reef (Wuruwijab)
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 7780.0, 2716.0 ), float2( 300.0, 260.0 ), 0.85 ) ); // Far East Reef (Serenthia/Drasillon)
					m = max( m, CalcShallowEllipse( WorldPosXZ, float2( 7960.0, 2356.0 ), float2( 250.0, 240.0 ), 0.85 ) ); // Far East Reef (Valdheim)
				}

				return m;
			#endif
		}
		
		struct SWaterParameters
		{
			float4 _ScreenSpacePos;
			float3 _WorldSpacePos;
			float2 _WorldUV;
			float  _Depth;
			float3 _FlowNormal;
			float  _FlowFoamMask;
			float  _NoiseScale;
			float  _WaveSpeedScale;
			float  _WaveNoiseFlattenMult;
			#ifdef WATER_LOCAL_SPACE_NORMALS
			float3 _Tangent;
			float3 _Bitangent;
			float3 _Normal;
			#endif
		};
		
		float CalcFoamFactor( float2 UV01, float2 WorldSpacePosXZ, float Depth, float FlowFoamMask, float3 FlowNormal )
		{
			// Foam calculation
			float2 NoiseUV = WorldSpacePosXZ * WaterFoamNoiseScale;
			float FoamNoise1 = PdxTex2D( FoamNoiseTexture, NoiseUV + float2(1,1) * JOMINIWATER_GlobalTime * WaterFoamNoiseSpeed ).r * 0.75;
			float FoamNoise2 = (PdxTex2D( FoamNoiseTexture, NoiseUV * 3 + float2(1,-1) * JOMINIWATER_GlobalTime * WaterFoamNoiseSpeed ).r - 0.5) * 0.5; // +/-0.25
			float FoamNoise3 = (PdxTex2D( FoamNoiseTexture, NoiseUV * 5 + float2(-1,0) * JOMINIWATER_GlobalTime * WaterFoamNoiseSpeed ).r - 0.5) * 0.25; // +/-0.125
			float FoamNoise = ( FoamNoise1 + FoamNoise2 + FoamNoise3 );

			float FoamMap = 1.0 - PdxTex2D( FoamMapTexture, UV01 ).r;
			float FoamBase = pow( FoamMap, 2.0 ) * 2.375 - 1.0;
			
			float NoiseCeiling = 2.0;
			float FoamFactor = smoothstep( FoamBase, FoamBase + NoiseCeiling, 1.0 - FoamNoise );
			//return FoamFactor;
			
			float FoamShoreMask = 1.0 - saturate( (WaterFoamShoreMaskDepth - Depth) * WaterFoamShoreMaskSharpness );
			//return FoamShoreMask;
			
			FoamFactor *= WaterFoamStrength * FoamShoreMask;
			//return FoamFactor;
			
			float3 Foam = PdxTex2D( FoamTexture, WorldSpacePosXZ * WaterFoamScale + FlowNormal.xz * WaterFoamDistortFactor ).rgb;
			//return Foam.r;
			float3 FoamRamp = PdxTex2DLod0( FoamRampTexture, float2( FoamFactor * FlowFoamMask, 0.5 ) ).rgb;
			//return FoamRamp.r;
			
			FoamFactor = saturate( dot( Foam, FoamRamp ) );
			
			return FoamFactor;
		}
		
		float3 CalcRefraction( float3 WorldSpacePos, float3 Normal, float2 ScreenPos, float3 WaterColor, float Depth )
		{
			float SnakeMask = CalcSnakeIslesMask( WorldSpacePos.xz );
			float WorldMask = CalcWorldShallowsMask( WorldSpacePos.xz );
			float ShallowWeight = 1.0 - smoothstep( 0.65, 3.35, Depth );
			float ArchMask = max( SnakeMask, WorldMask * ShallowWeight );
			float3 SunkenTurquoise = float3( 0.032, 0.315, 0.365 );
			float3 MidTropicalTeal = float3( 0.012, 0.145, 0.185 );

			float3 WaterColorMap = lerp( WaterColor, WaterColorMapTint, WaterColorMapTintFactor );
			if ( SnakeMask > 0.001 || WorldMask > 0.001 )
			{
				// Depth-driven tropical archipelago water: shallow inter-island shelves glow pale turquoise,
				// deeper channels naturally transition to rich tropical teal and outer deep sea.
				float SnakeShallow = 1.0 - smoothstep( 0.65, 3.05, Depth );
				float BlendFactor = max( SnakeMask * ( 0.25 + 0.65 * SnakeShallow ), WorldMask * ( 0.88 * ShallowWeight ) );
				float3 DepthWaterTint = lerp( MidTropicalTeal, SunkenTurquoise, max( SnakeShallow, ShallowWeight ) );
				WaterColorMap = lerp( WaterColorMap, DepthWaterTint, BlendFactor );
			}
			//return WaterColorMap;
			
			#ifdef JOMINI_REFRACTION_ENABLED
				float4 RefractionSample = PdxTex2DLod0( RefractionTexture, ScreenPos / ScreenResolution );
				float3 RefractionWorldSpacePos = DecompressWorldSpace( WorldSpacePos, RefractionSample.a );
				float RefractionDepth = WorldSpacePos.y - RefractionWorldSpacePos.y;
		
				Depth = min( Depth, RefractionDepth );
				//return vec3(Depth);
				float RefShoreDepth = lerp( WaterRefractionShoreMaskDepth, 1.4, ArchMask );
				float RefShoreSharpness = lerp( WaterRefractionShoreMaskSharpness, 1.0, ArchMask );
				float RefractionShoreMask = 1.0 - saturate( (RefShoreDepth - Depth) * RefShoreSharpness );
				//return vec3( RefractionShoreMask );
				
				float2 RefractionOffset = mul( ViewMatrix, float4( Normal.x, 0, Normal.z, 0 ) ).xy * float2(-1, 1);
				RefractionOffset *= WaterRefractionScale * lerp( 1.0, 0.28, ArchMask ) * RefractionShoreMask * WaterRefractionFade;
				//return float3( saturate( RefractionOffset ), 0 );
			
				float4 OffsetRefractionSample = PdxTex2DLod0( RefractionTexture, ( ScreenPos + RefractionOffset ) / ScreenResolution );
				float3 OffsetRefractionWorldSpacePos = DecompressWorldSpace( WorldSpacePos, OffsetRefractionSample.a );
				
				float OffsetStep = step( WorldSpacePos.y, OffsetRefractionWorldSpacePos.y );
				//return vec3( 1.0 - OffsetStep );
				RefractionSample = lerp( OffsetRefractionSample, RefractionSample, OffsetStep );
				RefractionWorldSpacePos = lerp( OffsetRefractionWorldSpacePos, RefractionWorldSpacePos, OffsetStep );
				RefractionDepth = WorldSpacePos.y - RefractionWorldSpacePos.y;
				//return RefractionSample.rgb;
				
				float2 RefractionWaterColorUV = float2( RefractionWorldSpacePos.x / JOMINIWATER_MapSize.x, 1.0 - RefractionWorldSpacePos.z / JOMINIWATER_MapSize.y );
				float3 RefractionWaterColorMap = PdxTex2D( WaterColorTexture, RefractionWaterColorUV ).rgb;
				RefractionWaterColorMap = lerp( RefractionWaterColorMap, WaterColorMapTint, WaterColorMapTintFactor );
				if ( SnakeMask > 0.001 || WorldMask > 0.001 )
				{
					float ShallowLift = 1.0 - smoothstep( 0.65, 2.85, RefractionDepth );
					float WorldLift = 1.0 - smoothstep( 0.65, 3.25, RefractionDepth );
					float LiftBlend = max( SnakeMask * ( 0.22 + 0.68 * ShallowLift ), WorldMask * ( 0.88 * WorldLift ) );
					float3 LocalTurquoise = lerp( MidTropicalTeal, SunkenTurquoise * 1.08, max( ShallowLift, WorldLift ) );
					RefractionWaterColorMap = lerp( RefractionWaterColorMap, LocalTurquoise, LiftBlend );
				}
			
				float3 Refraction = CalcTerrainUnderwaterSeeThrough( RefractionDepth, RefractionWorldSpacePos, RefractionWaterColorMap, RefractionSample.rgb );
				if ( ArchMask > 0.001 )
				{
					float3 ToCameraDir = normalize( CameraPosition.xyz - RefractionWorldSpacePos );
					float WaterDistance = max( RefractionDepth, 0.0 ) / max( ToCameraDir.y, 0.15 );
					float LocalDensity = lerp( WaterSeeThroughDensity, 0.34, ArchMask );
					float LocalShoreDepth = lerp( WaterSeeThroughShoreMaskDepth, 4.0, ArchMask );
					float LocalShoreSharpness = lerp( WaterSeeThroughShoreMaskSharpness, 0.50, ArchMask );
					float3 LocalRefraction = lerp( RefractionWaterColorMap, RefractionSample.rgb, saturate( exp( -LocalDensity * WaterDistance ) ) );
					float LocalShoreMask = 1.0 - saturate( (LocalShoreDepth - RefractionDepth) * LocalShoreSharpness );
					LocalRefraction = lerp( LocalRefraction, RefractionWaterColorMap, LocalShoreMask );
					Refraction = lerp( Refraction, LocalRefraction, ArchMask );
				}
				//return Refraction;
				
				Refraction = lerp( WaterColorMap, Refraction, pow( 1.0 - WaterZoomedInZoomedOutFactor, 2.0 ) );
			#else
				float3 Refraction = WaterColorMap;
			#endif
			
			return Refraction;
		}
		
		float3 CalcReflection( float3 Normal, float3 ToCameraDir )
		{
			float3 ReflectionNormal = Normal;
			ReflectionNormal.y += WaterReflectionNormalFlatten; // TODO, decay with distance?
			ReflectionNormal = normalize( ReflectionNormal );
			float3 ReflectionVector = reflect( -ToCameraDir, ReflectionNormal );
			float3 Reflection = PdxTexCube( ReflectionCubeMap, ReflectionVector ).rgb * WaterCubemapIntensity;
			
			return Reflection;
		}

		
		// This used to be the default lighting model, it has now been replaced
		// Moving it here because water is still using it and water shading is a bit special
		struct SWaterLightingProperties
		{
			float3 _WorldSpacePos;
			float3 _ToCameraDir;
			float3 _Normal;
			float3 _Diffuse;
		
			float3 _SpecularColor;
			float _Glossiness;
			float _NonLinearGlossiness;
		};
		
		#define PDX_GlossScale 11.0
		#define PDX_GlossBias 0.0
		#define PDX_MaxMipLevel 8.0
		float GetNonLinearGlossiness( float Glossiness )
		{
			return exp2( PDX_GlossScale * Glossiness + PDX_GlossBias );
		}
		
		float3 FresnelSchlick( float3 SpecularColor, float3 E, float3 H )
		{
			return SpecularColor + (vec3(1.0) - SpecularColor) * pow( 1.0 - saturate( dot(E, H) ), 5.0 );
		}
		
		SWaterLightingProperties GetLightingProperties( float3 WorldSpacePos, float3 Diffuse, float3 Normal, float4 Material )
		{
			float3 ToCameraDir = normalize( CameraPosition - WorldSpacePos );
			
			SWaterLightingProperties lightingProperties;
			lightingProperties._WorldSpacePos = WorldSpacePos;
			lightingProperties._ToCameraDir = ToCameraDir;
			lightingProperties._Normal = Normal;
			
			float SpecRemapped = Material.g * Material.g * 0.4;
			float Metalness = 1.0 - (1.0 - Material.b) * (1.0 - Material.b);
			float Glossiness = Material.a;
			lightingProperties._Diffuse = MetalnessToDiffuse( Metalness, Diffuse );
			lightingProperties._Glossiness = Glossiness;
			lightingProperties._SpecularColor = MetalnessToSpec( Metalness, Diffuse, SpecRemapped );
			lightingProperties._NonLinearGlossiness = GetNonLinearGlossiness( Glossiness );
			
			return lightingProperties;
		}
		
		float GetEnvmapMipLevel( float Glossiness )
		{
			return (1.0 - Glossiness) * (PDX_MaxMipLevel);
		}
		
		float3 FresnelGlossy( float3 SpecularColor, float3 E, float3 N, float Smoothness )
		{
			return SpecularColor + (max(vec3(Smoothness), SpecularColor) - SpecularColor) * pow(1.0 - saturate(dot(E, N)), 5.0);
		}
		
		float3 FresnelGlossy( SWaterLightingProperties Properties )
		{
			return FresnelGlossy( Properties._SpecularColor, Properties._ToCameraDir, Properties._Normal, Properties._Glossiness );
		}
		
		float3 GetReflectiveColor( SWaterLightingProperties Properties, PdxTextureSamplerCube EnvironmentMap, float EnvironmentMapIntensity )
		{		
			float3 ReflectionVector = reflect( -Properties._ToCameraDir, Properties._Normal );
			float MipmapIndex = GetEnvmapMipLevel( Properties._Glossiness );
			float3 ReflectiveColor = PdxTexCubeLod( EnvironmentMap, ReflectionVector, MipmapIndex ).rgb * EnvironmentMapIntensity;
			return ReflectiveColor * FresnelGlossy( Properties );
		}
		
		void ImprovedBlinnPhong( float3 LightColor, float3 ToLightDir, SWaterLightingProperties Properties, out float3 DiffuseLightOut, out float3 SpecularLightOut )
		{
			float3 H = normalize(Properties._ToCameraDir + ToLightDir);
			float NdotL = saturate(dot(Properties._Normal, ToLightDir));
			float NdotH = saturate(dot(Properties._Normal, H));
		
			float normalization = (Properties._NonLinearGlossiness + 2.0) / 8.0;
			float3 specColor = normalization * pow(NdotH, Properties._NonLinearGlossiness) * FresnelSchlick(Properties._SpecularColor, ToLightDir, H);
		
			DiffuseLightOut = LightColor * NdotL;
			SpecularLightOut = specColor * LightColor * NdotL;
		}
		
		void CalculateSunLight( SWaterLightingProperties Properties, float ShadowTerm, float3 ToSunDirection, out float3 DiffuseLightOut, out float3 SpecularLightOut )
		{
			float3 sunIntensity = SunDiffuse * SunIntensity * ShadowTerm;
			ImprovedBlinnPhong( sunIntensity, ToSunDirection, Properties, DiffuseLightOut, SpecularLightOut );
		}
		
		float3 AmbientLight( float3 WorldNormal, float3 AmbientColors[6] )
		{
			// add more of bottom ambient below objects
			WorldNormal = normalize(WorldNormal - smoothstep(-0.6, 0.5, dot(WorldNormal, float3(0, -1, 0))) * float3(0, 0.9, 0));
		
			float3 Squared = WorldNormal * WorldNormal;
			int3 isNegative = int3(lessThan(WorldNormal, vec3(0.0)));
			float3 Color = Squared.x * AmbientColors[isNegative.x] + Squared.y * AmbientColors[isNegative.y+2] + Squared.z * AmbientColors[isNegative.z+4];
		
			return Color;
		}
		
		float3 AmbientLight( float3 WorldNormal, float ShadowTerm ) 
		{	
			float3 AmbientColors[6];
			ShadowTerm = smoothstep( SHADOW_AMBIENT_MIN_FACTOR, SHADOW_AMBIENT_MAX_FACTOR, ShadowTerm );
			AmbientColors[0] = lerp( ShadowAmbientPosX, AmbientPosX, ShadowTerm );
			AmbientColors[1] = lerp( ShadowAmbientNegX, AmbientNegX, ShadowTerm );
			AmbientColors[2] = lerp( ShadowAmbientPosY, AmbientPosY, ShadowTerm );
			AmbientColors[3] = lerp( ShadowAmbientNegY, AmbientNegY, ShadowTerm );
			AmbientColors[4] = lerp( ShadowAmbientPosZ, AmbientPosZ, ShadowTerm );
			AmbientColors[5] = lerp( ShadowAmbientNegZ, AmbientNegZ, ShadowTerm );
		
			return AmbientLight( WorldNormal, AmbientColors );
		}
		
		float3 ComposeLight( SWaterLightingProperties Properties, float3 AmbientLight, float3 DiffuseLight, float3 SpecularLight )
		{
			float3 diffuse = ((AmbientLight + DiffuseLight) * Properties._Diffuse);
			float3 specular = SpecularLight;
			
			return diffuse + specular;
		}
		
		float3 ComposeLight( SWaterLightingProperties Properties, float ShadowTerm, float3 ToSunDirection, float3 DiffuseLight, float3 SpecularLight )
		{
			float NdotL = saturate( dot(Properties._Normal, ToSunDirection) );
			float3 AmbientColor = AmbientLight( Properties._Normal, NdotL * ShadowTerm );
			return ComposeLight( Properties, AmbientColor, DiffuseLight, SpecularLight );
		}
		
		
		float4 CalcWater( in SWaterParameters Input )
		{
			//return float4( Input._WorldUV, 0.0f, 1.0f );
			float4 WaterColorAndSpec = PdxTex2D( WaterColorTexture, Input._WorldUV );
			//return float4( WaterColorAndSpec.rgb, 1 );
			float GlossMap = WaterColorAndSpec.a;
			//return float4( vec3( GlossMap ), 1 );

			float3 ToCamera = CameraPosition.xyz - Input._WorldSpacePos;
			float3 ToCameraDir = normalize( ToCamera );

			// "Noise" normals
			float2 UVCoord = Input._WorldSpacePos.xz * float2(1, -1) * Input._NoiseScale;
			float3 NormalMap1 = SampleNormalMapTexture( AmbientNormalTexture, UVCoord, WaterWave1Scale, WaterWave1Rotation, JOMINIWATER_GlobalTime * WaterWave1Speed * Input._WaveSpeedScale, WaterWave1NormalFlatten * Input._WaveNoiseFlattenMult );
			float3 NormalMap2 = SampleNormalMapTexture( AmbientNormalTexture, UVCoord, WaterWave2Scale, WaterWave2Rotation, JOMINIWATER_GlobalTime * WaterWave2Speed * Input._WaveSpeedScale, WaterWave2NormalFlatten * Input._WaveNoiseFlattenMult );
			float3 NormalMap3 = SampleNormalMapTexture( AmbientNormalTexture, UVCoord, WaterWave3Scale, WaterWave3Rotation, JOMINIWATER_GlobalTime * WaterWave3Speed * Input._WaveSpeedScale, WaterWave3NormalFlatten * Input._WaveNoiseFlattenMult );
			//return float4( saturate( NormalMap1 ), 1 );
			
			//return float4( vec3( Input._FlowFoamMask ), 1 );
			//return float4( saturate( Input._FlowNormal ), 1 );
			
			float3 Normal = NormalMap1 + NormalMap2 + NormalMap3 + Input._FlowNormal;
			float ArchNormalMask = max( CalcSnakeIslesMask( Input._WorldSpacePos.xz ), CalcWorldShallowsMask( Input._WorldSpacePos.xz ) * ( 1.0 - smoothstep( 0.65, 3.35, Input._Depth ) ) );
			Normal.y *= lerp( 1.0, 1.65, ArchNormalMask );
			#ifdef WATER_LOCAL_SPACE_NORMALS
				float3x3 TBN = Create3x3( Input._Tangent, Input._Bitangent, Input._Normal );
				Normal = normalize( mul( Normal.xzy, TBN ) );
			#else
				Normal = normalize( Normal );
			#endif
			
			//return float4( saturate( Normal ), 1 );
			//Normal = Input._FlowNormal;
			
			float FoamFactor = CalcFoamFactor( Input._WorldUV, Input._WorldSpacePos.xz, Input._Depth, Input._FlowFoamMask, Input._FlowNormal );
			//return float4( vec3( FoamFactor ), 1 );
			
			float Facing = 1.0 - max( dot( Normal, ToCameraDir ), 0 );
			float3 WaterDiffuse = lerp( WaterColorDeep, WaterColorShallow, Facing );
			WaterDiffuse *= WaterDiffuseMultiplier;
			//return float4( WaterDiffuse, 1 );
			
			SWaterLightingProperties lightingProperties;
			lightingProperties._WorldSpacePos = Input._WorldSpacePos;
			lightingProperties._ToCameraDir = ToCameraDir;
			lightingProperties._Normal = Normal;
			lightingProperties._Diffuse = WaterDiffuse + FoamFactor;
			lightingProperties._Glossiness = lerp( WaterGlossBase, GlossMap, WaterZoomedInZoomedOutFactor );
			lightingProperties._SpecularColor = vec3(WaterSpecular);
			lightingProperties._NonLinearGlossiness = GetNonLinearGlossiness( lightingProperties._Glossiness ) * WaterGlossScale;
			
			float3 DiffuseLight = vec3(0.0);
			float3 SpecularLight = vec3(0.0);
			CalculateSunLight( lightingProperties, 1.0, WaterToSunDir, DiffuseLight, SpecularLight );
			
			float3 FinalColor = ComposeLight( lightingProperties, 1.0, WaterToSunDir, DiffuseLight, SpecularLight * WaterSpecularFactor );
			//return float4( WaterDiffuse, 1 );
			//return float4( DiffuseLight, 1 );
			//return float4( SpecularLight, 1 );
			//return float4( FinalColor, 1 );

			float3 Refraction = CalcRefraction( Input._WorldSpacePos, Normal, Input._ScreenSpacePos.xy, WaterColorAndSpec.rgb, Input._Depth );
			//return float4( Refraction, 1 );
		
			float3 Reflection = CalcReflection( Normal, ToCameraDir );
			//return float4( Reflection, 1 );
			
			float FresnelFactor = Fresnel( abs( dot( lightingProperties._ToCameraDir, Normal ) ), WaterFresnelBias, WaterFresnelPow );
			//return float4( vec3( FresnelFactor ), 1 );
			
			FinalColor += lerp( Refraction, Reflection, FresnelFactor );
			
			float WaterFade = 1.0 - saturate( (WaterFadeShoreMaskDepth - Input._Depth) * WaterFadeShoreMaskSharpness );
			//return float4( vec3( WaterFade ), 1 );
			
			#ifdef JOMINIWATER_BORDER_LERP
				float ExtraFade = 1.0 - (Input._WorldUV.x - 1.0) / JOMINIWATER_BorderLerpSize;
				WaterFade *= ExtraFade;
			#endif
			
			#ifdef eveningLight
				FinalColor *= 0.4;
			#endif
			#ifdef morningLight
				FinalColor *= 0.7;
			#endif
			#ifdef nightLight
				FinalColor *= 0.1;
			#endif
			
			return float4( FinalColor, WaterFade );
		}
		
		float4 CalcWater( VS_OUTPUT_WATER Input, out float Depth )
		{
			float Height = GetHeightMultisample( Input.WorldSpacePos.xz, 0.65 );
			Depth = Input.WorldSpacePos.y - Height;
			
			SWaterParameters Params;
			Params._ScreenSpacePos = Input.Position;
			Params._WorldSpacePos = Input.WorldSpacePos;
			Params._WorldUV = Input.UV01;
			Params._Depth = Depth;
			Params._NoiseScale = 0.05f;
			Params._WaveSpeedScale = 1.0f;
			Params._WaveNoiseFlattenMult = 1.0f;
			Params._FlowNormal = CalcFlow( FlowMapTexture, FlowNormalTexture, Params._WorldUV, Params._WorldSpacePos.xz, Params._FlowFoamMask );
			
			return CalcWater( Params );
		}
		
		float4 CalcWater( VS_OUTPUT_WATER Input )
		{
			float Depth;
			return CalcWater( Input, Depth );
		}
	]]
	
	MainCode JominiWaterPixelShader
	{
		Input = "VS_OUTPUT_WATER"
		Output = "PDX_COLOR"
		Code
		[[			
			PDX_MAIN
			{
				float4 Water = CalcWater( Input ); 
				Water.rgb = ApplyDistanceFog( Water.rgb, Input.WorldSpacePos );
				return Water;
			}
		]]
	}
}


BlendState BlendState
{
	BlendEnable = yes
	SourceBlend = "src_alpha"
	DestBlend = "inv_src_alpha"
	WriteMask = "RED|GREEN|BLUE"
}

RasterizerState RasterizerState
{
	DepthBias = -100
}
