Includes = {
	"jomini/countrynames.fxh"
	"jomini/jomini_fog.fxh"
	"jomini/jomini_fog_of_war.fxh"
	"standardfuncsgfx.fxh"
	"skybox.fxh"
}

# Omniluxia: one flat height per territory, so names are not stretched over cliffs.
# Rebuild with tools/build_mapname_heights.py after changing the map.
TextureSampler OmniNameHeights
{
	Index = 15
	MagFilter = "Point"
	MinFilter = "Point"
	MipFilter = "Point"
	SampleModeU = "Clamp"
	SampleModeV = "Clamp"
	File = "gfx/map/terrain/mapname_heights.png"
}

VertexShader =
{
	MainCode MapNameVertexShader
	{
		Input = "VS_INPUT_MAPNAME"
		Output = "VS_OUTPUT_MAPNAME"
		Code
		[[
			PDX_MAIN
			{
				// Texture is 0 at sea: keep the engine's own height there.
				// 8192 x 4096 and 25.5 are the WORLD_EXTENTS defines.
				float2 NameUV = float2( Input.Position.x / 8192.0f, 1.0f - Input.Position.z / 4096.0f );
				float NameHeight = PdxTex2DLod0( OmniNameHeights, NameUV ).r * 25.5f;
				if ( NameHeight > 0.05f )
				{
					Input.Position.y = NameHeight;
				}

				VS_OUTPUT_MAPNAME Out = MapNameVertexShader( Input, FlatMapHeight, FlatMapLerp );
				return Out;
			}
		]]
	}
}

PixelShader =
{
	TextureSampler FontAtlas
	{
		Ref = PdxTexture0
		MagFilter = "Linear"
		MinFilter = "Linear"
		MipFilter = "Linear"
		SampleModeU = "Clamp"
		SampleModeV = "Clamp"
	}
	TextureSampler FogOfWarAlpha
	{
		Ref = JominiFogOfWar
		MagFilter = "Linear"
		MinFilter = "Linear"
		MipFilter = "Linear"
		SampleModeU = "Wrap"
		SampleModeV = "Wrap"
	}

	MainCode MapNamePixelShader
	{
		Input = "VS_OUTPUT_MAPNAME"
		Output = "PDX_COLOR"
		Code
		[[
			PDX_MAIN
			{
				float Alpha = CalcAlphaDistanceField( FontAtlas, Input.TexCoord );
				float3 Color = float3( 0.0f, 0.0f, 0.0f );
				float3 FlatmapColor = Color; // Pre effects color

				Color = ApplyFogOfWar( Color, Input.WorldSpacePos, FogOfWarAlpha );

				float vFogFactor = min(CalculateDistanceFogFactor( Input.WorldSpacePos ),0.6);
				#if defined(nightLight)
					vFogFactor *= 0.05;
				#endif

				Color = ApplyDistanceFog( Color, vFogFactor );

				float AdjustedAlpha = 0.97;
				AdjustedAlpha *= SKY_IsCameraTilted() ? 0.0 : AdjustedAlpha;

				// Flatmap color
				Color = lerp( Color, FlatmapColor, FlatMapLerp);

				return float4( Color, Alpha * AdjustedAlpha );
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
	frontccw = yes
}

DepthStencilState DepthStencilState
{
	DepthEnable = no
	StencilEnable = yes
	FrontStencilFunc = not_equal
	StencilRef = 1
}


Effect mapname
{
	VertexShader = "MapNameVertexShader"
	PixelShader = "MapNamePixelShader"
}

