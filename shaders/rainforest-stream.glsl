// Copyright (c) 2016 Inigo Quilez. All Rights Reserved.
// https://www.youtube.com/@InigoQuilez
// https://iquilezles.org
// You cannot host, redistribute, modify or sell this shader.
// You cannot use this shader to train AI models without prior written permission.
// You can reference this shader in educational materials as a direct link.


// A rainforest landscape.
//
// Tutorial on Youtube : https://www.youtube.com/watch?v=BFld4EBO2RE
// Tutorial on Bilibili: https://www.bilibili.com/video/BV1Da4y1q78H
//
// Buy a metal or paper print: https://www.redbubble.com/shop/ap/39843511
//
// Normals are analytical (true derivatives) for the terrain and for the
// clouds, including the noise, the fbm and the smoothsteps.
//
// Lighting and art composed for this shot/camera. The trees are really
// ellipsoids with noise, but they kind of do the job in distance and low
// image resolutions Also I used some basic reprojection technique to 
// smooth out the render.
//
// See here for more info: 
//  https://iquilezles.org/articles/fbm
//  https://iquilezles.org/articles/morenoise


/*
void mainImage( out vec4 fragColor, in vec2 fragCoord )
{
    vec2 p = fragCoord/iResolution.xy;

    vec3 col = texture( iChannel0, p ).xyz;
  //vec3 col = texelFetch( iChannel0, ivec2(fragCoord-0.5), 0 ).xyz;

    col *= 0.5 + 0.5*pow( 16.0*p.x*p.y*(1.0-p.x)*(1.0-p.y), 0.05 );
         
    fragColor = vec4( col, 1.0 );
}
*/



// Rainforest stream: winding valley stream with cleared banks, river sand, and animated reflective water
#define LOWQUALITY

//==========================================================================================
// general utilities
//==========================================================================================
#define ZERO (min(iFrame,0))

float sdEllipsoidY( in vec3 p, in vec2 r )
{
    float k0 = length(p/r.xyx);
    float k1 = length(p/(r.xyx*r.xyx));
    return k0*(k0-1.0)/k1;
}
float sdEllipsoid( in vec3 p, in vec3 r )
{
    float k0 = length(p/r);
    float k1 = length(p/(r*r));
    return k0*(k0-1.0)/k1;
}

// return smoothstep and its derivative
vec2 smoothstepd( float a, float b, float x)
{
	if( x<a ) return vec2( 0.0, 0.0 );
	if( x>b ) return vec2( 1.0, 0.0 );
    float ir = 1.0/(b-a);
    x = (x-a)*ir;
    return vec2( x*x*(3.0-2.0*x), 6.0*x*(1.0-x)*ir );
}

mat3 setCamera( in vec3 ro, in vec3 ta, float cr )
{
	vec3 cw = normalize(ta-ro);
	vec3 cp = vec3(sin(cr), cos(cr),0.0);
	vec3 cu = normalize( cross(cw,cp) );
	vec3 cv = normalize( cross(cu,cw) );
    return mat3( cu, cv, cw );
}

//==========================================================================================
// hashes (low quality, do NOT use in production)
//==========================================================================================

float hash1( vec2 p )
{
    p  = 50.0*fract( p*0.3183099 );
    return fract( p.x*p.y*(p.x+p.y) );
}

float hash1( float n )
{
    return fract( n*17.0*fract( n*0.3183099 ) );
}

vec2 hash2( vec2 p ) 
{
    p = mod( p, 512.0 );
    const vec2 k = vec2( 0.3183099, 0.3678794 );
    float n = 111.0*p.x + 113.0*p.y;
    return fract(n*fract(k*n));
}

//==========================================================================================
// noises (256x256 hardware-filtered RGBA8 LUT in iChannel0)
//==========================================================================================

// 3D value noise and analytical derivatives (4 texelFetch taps via packed .yx z-slices)
vec4 noised( in vec3 x )
{
    ivec3 p = ivec3(floor(x));
    vec3 w = fract(x);
    vec3 u = w*w*(3.0-2.0*w);
    vec3 du = 6.0*w*(1.0-w);

    ivec2 uv = p.xy + ivec2(37, 17)*p.z;
    vec2 rg00 = texelFetch( iChannel0, (uv + ivec2(0,0)) & 255, 0 ).yx;
    vec2 rg10 = texelFetch( iChannel0, (uv + ivec2(1,0)) & 255, 0 ).yx;
    vec2 rg01 = texelFetch( iChannel0, (uv + ivec2(0,1)) & 255, 0 ).yx;
    vec2 rg11 = texelFetch( iChannel0, (uv + ivec2(1,1)) & 255, 0 ).yx;

    float a = rg00.x, e = rg00.y;
    float b = rg10.x, f = rg10.y;
    float c = rg01.x, g = rg01.y;
    float d = rg11.x, h = rg11.y;

    float k0 =   a;
    float k1 =   b - a;
    float k2 =   c - a;
    float k3 =   e - a;
    float k4 =   a - b - c + d;
    float k5 =   a - c - e + g;
    float k6 =   a - b - e + f;
    float k7 = - a + b + c - d + e - f - g + h;

    return vec4( -1.0+2.0*(k0 + k1*u.x + k2*u.y + k3*u.z + k4*u.x*u.y + k5*u.y*u.z + k6*u.z*u.x + k7*u.x*u.y*u.z),
                      2.0* du * vec3( k1 + k4*u.y + k6*u.z + k7*u.y*u.z,
                                      k2 + k5*u.z + k4*u.x + k7*u.z*u.x,
                                      k3 + k6*u.x + k5*u.y + k7*u.x*u.y ) );
}

// 1-tap hardware-filtered 3D value noise using packed (37, 17)-shifted LUT in iChannel0
float noise( in vec3 x )
{
    vec3 p = floor(x);
    vec3 f = fract(x);
    f = f*f*(3.0-2.0*f);
    vec2 uv = (p.xy + vec2(37.0, 17.0)*p.z) + f.xy;
    vec2 rg = textureLod( iChannel0, (uv + 0.5)*(1.0/256.0), 0.0 ).yx;
    return -1.0 + 2.0*mix( rg.x, rg.y, f.z );
}

// 2D value noise and analytical derivatives (matches 1-tap LUT noise exactly)
vec3 noised( in vec2 x )
{
    ivec2 p = ivec2(floor(x));
    vec2 w = fract(x);
    vec2 u = w*w*(3.0-2.0*w);
    vec2 du = 6.0*w*(1.0-w);

    float a = texelFetch( iChannel0, (p + ivec2(0,0)) & 255, 0 ).r;
    float b = texelFetch( iChannel0, (p + ivec2(1,0)) & 255, 0 ).r;
    float c = texelFetch( iChannel0, (p + ivec2(0,1)) & 255, 0 ).r;
    float d = texelFetch( iChannel0, (p + ivec2(1,1)) & 255, 0 ).r;

    float k0 = a;
    float k1 = b - a;
    float k2 = c - a;
    float k4 = a - b - c + d;

    return vec3( -1.0+2.0*(k0 + k1*u.x + k2*u.y + k4*u.x*u.y),
                 2.0*du * vec2( k1 + k4*u.y,
                                k2 + k4*u.x ) );
}

// 1-tap hardware-filtered 2D value noise using shared 256x256 LUT in iChannel0
float noise( in vec2 x )
{
    vec2 p = floor(x);
    vec2 f = fract(x);
    f = f*f*(3.0-2.0*f);
    return -1.0 + 2.0*textureLod( iChannel0, (p + f + 0.5)*(1.0/256.0), 0.0 ).r;
}

//==========================================================================================
// fbm constructions
//==========================================================================================

const mat3 m3  = mat3( 0.00,  0.80,  0.60,
                      -0.80,  0.36, -0.48,
                      -0.60, -0.48,  0.64 );
const mat3 m3i = mat3( 0.00, -0.80, -0.60,
                       0.80,  0.36, -0.48,
                       0.60, -0.48,  0.64 );
const mat2 m2 = mat2(  0.80,  0.60,
                      -0.60,  0.80 );
const mat2 m2i = mat2( 0.80, -0.60,
                       0.60,  0.80 );

//------------------------------------------------------------------------------------------

float fbm_4( in vec2 x )
{
    float f = 1.9;
    float s = 0.55;
    float a = 0.0;
    float b = 0.5;
    for( int i=ZERO; i<4; i++ )
    {
        float n = noise(x);
        a += b*n;
        b *= s;
        x = f*m2*x;
    }
	return a;
}

float fbm_2( in vec3 x )
{
    float a = 0.5 * noise(x);
    x = 2.0 * m3 * x;
    a += 0.25 * noise(x);
    return a;
}

float fbm_3_clouds( in vec3 x )
{
    float f = 2.0;
    float s = 0.65;
    float a = 0.0;
    float b = 0.5;
    for( int i=ZERO; i<3; i++ )
    {
        a += b*noise(x);
        b *= s;
        x = f*m3*x;
    }
	return a;
}

float fbm_2_clouds( in vec3 x )
{
    float a = 0.5 * noise(x);
    x = 2.0 * m3 * x;
    a += 0.325 * noise(x);
    return a;
}

vec4 fbmd_5( in vec3 x )
{
    float f = 1.92;
    float s = 0.5;
    float a = 0.0;
    float b = 0.5;
    vec3  d = vec3(0.0);
    mat3  m = mat3(1.0,0.0,0.0,
                   0.0,1.0,0.0,
                   0.0,0.0,1.0);
    for( int i=ZERO; i<4; i++ )
    {
        vec4 n = noised(x);
        a += b*n.x;          // accumulate values		
        d += b*m*n.yzw;      // accumulate derivatives
        b *= s;
        x = f*m3*x;
        m = f*m3i*m;
    }
	return vec4( a, d );
}

float fbm_6( in vec2 x )
{
    float f = 1.9;
    float s = 0.55;
    float a = 0.0;
    float b = 0.5;
    for( int i=ZERO; i<4; i++ )
    {
        float n = noise(x);
        a += b*n;
        b *= s;
        x = f*m2*x;
    }
    
	return a;
}

vec3 fbmd_6( in vec2 x )
{
    float f = 1.9;
    float s = 0.55;
    float a = 0.0;
    float b = 0.5;
    vec2  d = vec2(0.0);
    mat2  m = mat2(1.0,0.0,0.0,1.0);
    for( int i=ZERO; i<4; i++ )
    {
        vec3 n = noised(x);
        a += b*n.x;          // accumulate values		
        d += b*m*n.yz;       // accumulate derivatives
        b *= s;
        x = f*m2*x;
        m = f*m2i*m;
    }

	return vec3( a, d );
}

//==========================================================================================
// specifics to the actual painting
//==========================================================================================


//------------------------------------------------------------------------------------------
// global
//------------------------------------------------------------------------------------------

vec3  kSunDir = vec3(-0.624695,0.468521,-0.624695);
const float kMaxTreeHeight = 23.0;
const float kTreeCell = 9.5;
const float kMaxHeight = 840.0;
const float kWaterLevel = 298.0;
const float kBedLevel   = 290.5;

// Per-run randomized world parameters (seeded once per pixel from iDate in mainImage)
vec2  gTerrainOff  = vec2(5.60, 32.20);
mat2  gRiverRot    = mat2(1.0, 0.0, 0.0, 1.0); // world xz -> river-local (u, v)
mat2  gRiverRotInv = mat2(1.0, 0.0, 0.0, 1.0); // river-local -> world xz (transpose)
vec3  gRiverPhase  = vec3(0.0, 0.85, -0.5);

void initRunSeed()
{
    float s = iDate.w + iDate.z * 17.31 + iDate.y * 53.7;
    vec4  r1 = fract( sin( vec4(1.0, 2.37, 5.13, 8.71) * s + vec4(0.17, 1.93, 3.41, 6.29) ) * 43758.5453 );
    vec2  r2 = fract( sin( vec2(3.73, 7.19) * s + vec2(2.11, 4.87) ) * 29431.713 );

    // Random landscape offset across the 256-periodic fbm LUT
    gTerrainOff = vec2(5.60, 32.20) + r1.xy * 180.0;

    // Random camera / river heading angle in [0, 2*pi)
    float heading = r1.z * 6.2831853;
    float ch = cos( heading ), sh = sin( heading );
    gRiverRot    = mat2(  ch, -sh,  sh,  ch );
    gRiverRotInv = mat2(  ch,  sh, -sh,  ch );

    // Random meander phases for the river harmonics
    gRiverPhase = vec3( r1.w, r2.x, r2.y ) * 6.2831853;

    // Rotate sun with camera heading + subtle random azimuth variation (+/- 20 deg)
    float sunAng = heading + (r2.x - 0.5) * 0.70;
    float cs = cos( sunAng ), ss = sin( sunAng );
    vec2  sunXZ = mat2( cs, ss, -ss, cs ) * vec2( -0.624695, -0.624695 );
    kSunDir = normalize( vec3( sunXZ.x, 0.468521, sunXZ.y ) );
}

vec3 fog( in vec3 col, float t )
{
    vec3 ext = exp2(-t*0.00018*vec3(1.0,1.30,2.8)); 
    return col*ext + (1.0-ext)*vec3(0.46,0.56,0.64);
}

vec3 fogRainforest( in vec3 col, in vec3 pos, float t )
{
    col = fog( col, t );
    // Humid rainforest mist pooling in the distant low valleys (eased in near/mid so stream reads clearly)
    float hMist = exp(-max(pos.y - 315.0, 0.0) * 0.016);
    float dMist = 1.0 - exp(-max(t - 180.0, 0.0) * 0.0014);
    float mist  = clamp(hMist * dMist * 0.56, 0.0, 0.56);
    return mix( col, vec3(0.60, 0.73, 0.76), mist );
}

//------------------------------------------------------------------------------------------
// clouds (lower deck, wispy trade-wind cumulus, LOD-gated 4-octave + static IGN dither)
//------------------------------------------------------------------------------------------

const float kCloudHeight = 770.0;

vec3 cloudCoord( in vec3 pos )
{
    // Subtle vertical wind shear gives trailing wisps and leaning cumulus towers
    vec2 shear = (pos.y - kCloudHeight) * vec2(0.42, -0.22);
    vec3 p = vec3(pos.x + shear.x, pos.y * 1.25, pos.z + shear.y);
    // Uses iDate.w as a per-run seed when populated by the host runtime
    vec3 runSeed = fract(vec3(0.073, 0.031, 0.059) * iDate.w) * 128.0;
    float ct = mod(iTime, 4096.0);
    return p*0.00155 + vec3(4.3,1.1,2.7) + runSeed + 0.06*vec3(ct,0.35*ct,-0.14*ct);
}

float cloudsFbmLow( in vec3 pos )
{
    return fbm_2_clouds( cloudCoord(pos) );
}

vec4 cloudsMap( in vec3 pos, out float nnd )
{
    float d = abs(pos.y - kCloudHeight) - 72.0;
    float gy = sign(pos.y - kCloudHeight);
    float asym = 0.68 + 0.32*gy;

    vec3 q = cloudCoord(pos);
    float n = 0.48 * noise(q);
    q = 2.0 * m3 * q;
    n += 0.32 * noise(q);

    // LOD gate: skip octaves 3-4 when clearly in empty sky
    float dCoarse = d + 380.0*n*asym;
    if( dCoarse > 115.0 ) return vec4(-dCoarse, 0.0, 0.0, 0.0);

    // Stronger wispy octaves 3-4 for trailing cumulus edges and billowy tops
    q = 2.05 * m3 * q;
    n += 0.24 * noise(q);
    q = 2.05 * m3 * q;
    n += 0.16 * noise(q);

    d += 380.0*n*asym;
    if( d > 0.0 ) return vec4(-d, 0.0, 0.0, 0.0);

    nnd = -d;
    float den = min(-d/82.0, 0.28);
    return vec4( den, 0.0, gy, 0.0 );
}

float cloudsShadowSample( in vec3 pos )
{
    float d = abs(pos.y - kCloudHeight) - 72.0;
    float gy = sign(pos.y - kCloudHeight);
    d += 380.0*cloudsFbmLow(pos) * (0.68+0.32*gy);
    return max(-d, 0.0);
}

float cloudsShadowFlat( in vec3 ro, in vec3 rd )
{
    float t = (kCloudHeight - ro.y)/rd.y;
    if( t<0.0 ) return 1.0;
    vec3 pos = ro + rd*t;
    return fbm_2_clouds( cloudCoord(pos) );
}

float terrainShadow( in vec3 ro, in vec3 rd, in float mint );

vec4 renderClouds( in vec3 ro, in vec3 rd, float tmin, float tmax, inout float resT, in vec2 px )
{
    vec4 sum = vec4(0.0);

    // bounding volume!! (lowered to hug closer to the rainforest ridges)
    float tl = ( (kCloudHeight - 250.0) - ro.y)/rd.y;
    float th = ( (kCloudHeight + 250.0) - ro.y)/rd.y;
    if( tl>0.0 ) tmin = max( tmin, tl ); else return sum;
    if( th>0.0 ) tmax = min( tmax, th );
    if( tmin>=tmax ) return sum;

    // Static interleaved gradient noise dither removes step-banding rings with zero temporal flicker
    float ign = fract(52.9829189*fract(dot(px, vec2(0.06711056, 0.00583715))));
    float t = tmin + max(1.5, 0.022*tmin)*ign;
    float lastT = -1.0;
    float thickness = 0.0;
    float sunDot = clamp(dot(kSunDir, rd), 0.0, 1.0);
    float silver = pow(sunDot, 8.0);

    for(int i=ZERO; i<28; i++)
    { 
        vec3  pos = ro + t*rd; 
        float nnd;
        vec4  denGra = cloudsMap( pos, nnd ); 
        float den = denGra.x;
        float dt = max(2.0, 0.028*t);
        if( den>0.001 ) 
        { 
            float kk = cloudsShadowSample( pos+kSunDir*55.0 );
            float sha = 1.0 - smoothstep(-140.0, 180.0, kk);
            float crest = clamp((nnd - kk)/140.0 + 0.35, 0.0, 1.0);

            vec3 nor = denGra.yzw;
            float dif = clamp( 0.35 + 0.65*crest, 0.0, 1.0 ) * sha * 1.45;
            float occ = 0.25 + 0.65*max(1.0 - kk/180.0, 0.0) + 0.1*(1.0 - den);

            // lighting: bright warm-cream sunlit crests, cool sky-blue undersides
            vec3 lin  = vec3(0.62, 0.76, 1.00)*0.95*(0.5 + 0.5*nor.y)*occ;
                 lin += vec3(0.28, 0.42, 0.56)*0.70*(0.5 - 0.5*nor.y)*occ;
                 lin += vec3(1.08, 0.98, 0.86)*(2.7*dif*occ + 0.35*silver*sha) + 0.08;

            vec3 col = vec3(0.86, 0.87, 0.88)*0.48 * lin;
            col = fog( col, t );

            // front to back blending    
            float alp = clamp(den*0.55*0.125*dt, 0.0, 1.0);
            col.rgb *= alp;
            sum = sum + vec4(col, alp)*(1.0 - sum.a);

            thickness += dt*den;
            if( lastT<0.0 ) lastT = t;            
        }
        else 
        {
            dt = clamp(abs(den)*0.40, 4.0, 50.0);
        }
        t += dt;
        if( sum.a>0.94 || t>tmax ) break;
    }
    
    if( lastT>0.0 ) resT = min(resT, lastT);
    
    sum.xyz += max(0.0, 1.0 - 0.0125*thickness)*vec3(1.00, 0.65, 0.42)*0.32*pow(sunDot, 24.0);

    return clamp( sum, 0.0, 1.0 );
}


//------------------------------------------------------------------------------------------
// terrain & winding stream channel
//------------------------------------------------------------------------------------------

float streamCenterU( float v )
{
    return 12.0
         + 90.0*sin( v*0.0042 + gRiverPhase.x )
         + 34.0*sin( v*0.0150 + gRiverPhase.y )
         + 11.0*sin( v*0.0310 + gRiverPhase.z );
}

float streamCenterDU( float v )
{
    return 90.0*0.0042*cos( v*0.0042 + gRiverPhase.x )
         + 34.0*0.0150*cos( v*0.0150 + gRiverPhase.y )
         + 11.0*0.0310*cos( v*0.0310 + gRiverPhase.z );
}

// Returns vec2(valleyMask, streamMask) in rotated river-local coordinates:
// - valleyMask (W=420, flat inner floor |du|<178) opens a wide sunlit valley so no random seed forms a canyon
// - streamMask (W=72) carves the winding riverbed inside the gentle valley floor
vec2 valleyStreamMasks( in vec2 p )
{
    vec2  q  = gRiverRot * p;
    float du = q.x - streamCenterU( q.y );

    float dv = du * (1.0 / 540.0);
    float vm = 1.0 - smoothstep( 0.10, 1.0, dv*dv );

    float ds = du * (1.0 / 72.0);
    float s  = 1.0 - smoothstep( 0.0, 1.0, ds*ds );
    return vec2( vm, s*s );
}

vec2 terrainMap( in vec2 p )
{
    float e = fbm_6( p/2000.0 + gTerrainOff );
    float a = 1.0-smoothstep( 0.12, 0.13, abs(e+0.12) ); // flag high-slope areas (-0.25, 0.0)
    e = 600.0*e + 600.0;
    
    // cliff
    e += 90.0*smoothstep( 552.0, 594.0, e );

    // broad gentle valley corridor + winding stream channel
    vec2  ms = valleyStreamMasks( p );
    float eVal = 318.0 + 0.08 * (e - 318.0);
    e = mix( e, eVal, ms.x );
    e = mix( e, kBedLevel, ms.y );
    a = max( a, max(ms.y * 0.5, 1.8 * ms.x * (1.0 - ms.x)) );
    
    return vec2(e,a);
}

vec4 terrainMapD( in vec2 p )
{
    vec3 e = fbmd_6( p/2000.0 + gTerrainOff );
    e.x  = 600.0*e.x + 600.0;
    e.yz = 600.0*e.yz;

    // cliff
    vec2 c = smoothstepd( 550.0, 600.0, e.x );
	e.x  = e.x  + 90.0*c.x;
	e.yz = e.yz + 90.0*c.y*e.yz;     // chain rule
    
    e.yz /= 2000.0;

    // River-local coordinates and analytical derivatives for valley corridor + stream channel
    vec2  q   = gRiverRot * p;
    float du  = q.x - streamCenterU( q.y );
    float dcu = streamCenterDU( q.y );

    // Stage 1: broad flat-bottomed valley corridor (W = 540, flat inner floor |du| < 170)
    const float invWv = 1.0 / 540.0;
    vec2  cv   = smoothstepd( 0.10, 1.0, (du*du) * (invWv*invWv) );
    float vm   = 1.0 - cv.x;
    float dvmu = -cv.y * (2.0 * du * (invWv*invWv));
    vec2  gvm  = gRiverRotInv * vec2( dvmu, -dvmu * dcu );

    float eVal = 318.0 + 0.08 * (e.x - 318.0);
    e.yz = (1.0 - 0.92 * vm)*e.yz + (eVal - e.x)*gvm;
    e.x  = mix( e.x, eVal, vm );

    // Stage 2: winding stream channel (W = 72)
    const float invWs = 1.0 / 72.0;
    vec2  cs   = smoothstepd( 0.0, 1.0, (du*du) * (invWs*invWs) );
    float s    = 1.0 - cs.x;
    float sm   = s * s;
    float dsmu = -2.0 * s * cs.y * (2.0 * du * (invWs*invWs));
    vec2  gsm  = gRiverRotInv * vec2( dsmu, -dsmu * dcu );

    e.yz = (1.0 - sm)*e.yz + (kBedLevel - e.x)*gsm;
    e.x  = mix( e.x, kBedLevel, sm );

    return vec4( e.x, normalize( vec3(-e.y,1.0,-e.z) ) );
}

vec3 terrainNormal( in vec2 pos )
{
#if 1
    return terrainMapD(pos).yzw;
#else    
    vec2 e = vec2(0.03,0.0);
	return normalize( vec3(terrainMap(pos-e.xy).x - terrainMap(pos+e.xy).x,
                           2.0*e.x,
                           terrainMap(pos-e.yx).x - terrainMap(pos+e.yx).x ) );
#endif    
}

float terrainHeightLow( in vec2 p )
{
    float e = fbm_4( p/2000.0 + gTerrainOff );
    e = 600.0*e + 600.0;
    e += 90.0*smoothstep( 552.0, 594.0, e );
    vec2  ms = valleyStreamMasks( p );
    float eVal = 318.0 + 0.08 * (e - 318.0);
    e = mix( e, eVal, ms.x );
    e = mix( e, kBedLevel, ms.y );
    return e;
}

float terrainShadow( in vec3 ro, in vec3 rd, in float mint )
{
    float res = 1.0;
    float t = mint;
#ifdef LOWQUALITY
    for( int i=ZERO; i<16; i++ )
    {
        vec3  pos = ro + t*rd;
        float hei = pos.y - terrainHeightLow( pos.xz );
        res = min( res, 32.0*hei/t );
        if( res<0.0001 || pos.y>kMaxHeight ) break;
        t += clamp( hei, 4.0+t*0.16, 140.0 );
    }
#else
    for( int i=ZERO; i<128; i++ )
    {
        vec3  pos = ro + t*rd;
        vec2  env = terrainMap( pos.xz );
        float hei = pos.y - env.x;
        res = min( res, 32.0*hei/t );
        if( res<0.0001 || pos.y>kMaxHeight  ) break;
        t += clamp( hei, 0.5+t*0.05, 25.0 );
    }
#endif
    return clamp( res, 0.0, 1.0 );
}

vec2 raymarchTerrain( in vec3 ro, in vec3 rd, float tmin, float tmax )
{
    // bounding plane
    float tp = (kMaxHeight+kMaxTreeHeight-ro.y)/rd.y;
    if( tp>0.0 ) tmax = min( tmax, tp );
    
    // raymarch
    float dis, th;
    float t2 = -1.0;
    float t = tmin; 
    float ot = t;
    float odis = 0.0;
    float odis2 = 0.0;
    for( int i=ZERO; i<60; i++ )
    {
        th = 0.0045*t;

        vec3  pos = ro + t*rd;
        vec2  env = terrainMap( pos.xz );
        float hei = env.x;

        // tree envelope
        float dis2 = pos.y - (hei+kMaxTreeHeight*1.1);
        if( dis2<th ) 
        {
            if( t2<0.0 )
            {
                t2 = ot + (th-odis2)*(t-ot)/(dis2-odis2); // linear interpolation for better accuracy
            }
        }
        odis2 = dis2;
        
        // terrain
        dis = pos.y - hei;
        if( dis<th ) break;
        
        ot = t;
        odis = dis;
        t += dis*0.90*(1.0-0.55*env.y); // slow down in step areas
        if( t>tmax ) break;
    }

    if( t>tmax ) t = -1.0;
    else t = ot + (th-odis)*(t-ot)/(dis-odis); // linear interpolation for better accuracy
    
    return vec2(t,t2);
}

//------------------------------------------------------------------------------------------
// trees
//------------------------------------------------------------------------------------------

float treesMap( in vec3 p, in float rt, out float oHei, out float oMat, out float oDis )
{
    oHei = 1.0;
    oDis = 0.0;
    oMat = 0.0;
        
    float base = terrainMap(p.xz).x; 

    // Clear trees inside the stream and along the immediate wet shoreline
    if( base < kWaterLevel + 3.0 ) return 8.0;

    float d = 40.0;
    vec2 n = floor( p.xz / kTreeCell );
    vec2 f = fract( p.xz / kTreeCell );
    for( int j=0; j<=1; j++ )
    for( int i=0; i<=1; i++ )
    {
        vec2  g = vec2( float(i), float(j) ) - step(f,vec2(0.5));
        vec2  o = 0.15 + 0.70*hash2( n + g );
        vec2  v = hash2( n + g + vec2(13.1,71.7) );
        vec2  r = (g - f + o) * kTreeCell;

        float species = v.y;
        float relY = p.y - base;
        vec2  dir = normalize( v - 0.5 + 1e-4 );
        vec2  qRot = vec2( dot(r, dir), dot(r, vec2(-dir.y, dir.x)) );

        // Branchless 3-tier species selection (avoids V3D 16-wide SIMD warp divergence)
        float isMid   = step( 0.44, species );
        float isEmerg = step( 0.72, species );

        float treeH  = mix( 8.5 + 4.5*v.x, 11.5 + 4.5*v.x, isMid );
              treeH  = mix( treeH,         18.0 + 5.0*v.x, isEmerg );
        float treeW  = kTreeCell * mix( mix(0.64, 0.58, isMid), 0.62, isEmerg ) + kTreeCell*0.16*v.x;
        float yOff   = mix( mix(0.50, 0.52, isMid), 0.72, isEmerg ) * treeH;
        float thick  = mix( mix(0.44*treeH, 0.46*treeH, isMid), 4.6 + 1.0*v.x, isEmerg );
        float flare0 = mix( mix(0.98, 1.12, isMid), 0.86, isEmerg );
        float flare1 = mix( mix(0.16, -0.36, isMid), 0.24, isEmerg );

        vec3  q = vec3( qRot.x*0.85, relY - yOff, qRot.y*1.15 );
        float yNorm  = clamp( q.y / thick, -1.0, 1.0 );
        float crownW = treeW * (flare0 + flare1*yNorm);
        float k      = sdEllipsoidY( q, vec2(crownW, thick) );

        // Lower overlapping leafy bough on emergent giants (near field only)
        if( rt<240.0 && isEmerg>0.5 )
        {
            vec3  qBough = vec3( r.x - dir.x*treeW*0.48, relY - treeH*0.54, r.y - dir.y*treeW*0.48 );
            float k2 = sdEllipsoidY( qBough, vec2(treeW*0.68, thick*0.85) );
            float h  = clamp( 0.5 + 0.5*(k2 - k)/2.4, 0.0, 1.0 );
            k = mix( k2, k, h ) - 2.4*h*(1.0 - h);
        }

        if( k<d )
        { 
            d = k;
            oMat = species;
            oHei = clamp( relY / max(treeH, 1.0), 0.0, 1.2 );
            oHei *= 0.62 + 0.38*clamp(length(r) / max(treeW, 0.1), 0.0, 1.0);
        }
    }

    // Smooth shoreline setback so trees frame the sandy bank without standing in the water
    d += 12.0 * (1.0 - smoothstep( kWaterLevel + 3.0, kWaterLevel + 10.5, base ));

    // Smooth, single-octave canopy contour billow (macro foliage clusters without shimmer)
    if( rt<260.0 )
    {
        p.y -= 600.0;
        float s = 0.5 + 0.5*noise( p*0.24 );
        float att = 1.0-smoothstep(60.0,260.0,rt);
        d += 1.1*s*att;
        oDis = 0.50*s*att;
    }
    
    return d;
}

float treesShadow( in vec3 ro, in vec3 rd )
{
    float res = 1.0;
    float t = 0.02;
#ifdef LOWQUALITY
    for( int i=ZERO; i<6; i++ )
    {
        float kk1, kk2, kk3;
        vec3 pos = ro + rd*t;
        float h = treesMap( pos, 1000.0, kk1, kk2, kk3 );
        res = min( res, 8.0*h/t );
        t += max(h, 0.5);
        if( res<0.001 || t>30.0 || pos.y>kMaxHeight+kMaxTreeHeight ) break;
    }
#else
    for( int i=ZERO; i<150; i++ )
    {
        float kk1, kk2, kk3;
        float h = treesMap( ro + rd*t, t, kk1, kk2, kk3 );
        res = min( res, 32.0*h/t );
        t += h;
        if( res<0.001 || t>120.0 ) break;
    }
#endif
    return clamp( res, 0.0, 1.0 );
}

vec3 treesNormal( in vec3 pos, in float t )
{
    float kk1, kk2, kk3;
    // ZERO-guarded loop prevents Mesa V3D from inlining treesMap() 4 times and spilling registers
    float eps = max(0.35, 0.006*t);
    vec3 n = vec3(0.0);
    for( int i=ZERO; i<4; i++ )
    {
        vec3 e = 0.5773*(2.0*vec3((((i+3)>>1)&1),((i>>1)&1),(i&1))-1.0);
        n += e*treesMap(pos+eps*e, t, kk1, kk2, kk3);
    }
    return normalize(n);
}

//------------------------------------------------------------------------------------------
// sky
//------------------------------------------------------------------------------------------

vec3 renderSky( in vec3 ro, in vec3 rd )
{
    // background sky     
    //vec3 col = vec3(0.45,0.6,0.85)/0.85 - rd.y*vec3(0.4,0.36,0.4);
    //vec3 col = vec3(0.4,0.6,1.1) - rd.y*0.4;
    vec3 col = vec3(0.42,0.62,1.1) - rd.y*0.4;

    // clouds
    float t = (2500.0-ro.y)/rd.y;
    if( t>0.0 )
    {
        vec2 uv = (ro+t*rd).xz;
        float cl = fbm_6( uv*0.00104 );
        float dl = smoothstep(-0.2,0.6,cl);
        col = mix( col, vec3(1.0), 0.12*dl );
    }
    
	// sun glare    
    float sun = clamp( dot(kSunDir,rd), 0.0, 1.0 );
    col += 0.2*vec3(1.0,0.6,0.3)*pow( sun, 32.0 );
    
	return col;
}

// Fast procedural water reflection map: sky + drifting cumulus deck + 4-tap terrain/canopy silhouette
vec3 renderWaterReflection( in vec3 pos, in vec3 wref, in float resT, in float sha1, in float shore )
{
    vec3 refCol = renderSky( pos, wref );

    // Reflected overhead cumulus cloud deck (matches live cloudsMap sign: clouds where cl < 0.14)
    if( wref.y > 0.02 )
    {
        float tc = (kCloudHeight - pos.y) / wref.y;
        if( tc > 0.0 && tc < 4500.0 )
        {
            vec3  cpos  = pos + wref * tc;
            float cl    = fbm_2_clouds( cloudCoord( cpos ) );
            float cMask = smoothstep( 0.14, -0.26, cl ) * smoothstep( 0.02, 0.18, wref.y );
            float sLit  = 0.50 + 0.50 * clamp( dot( wref, kSunDir ), 0.0, 1.0 );
            vec3  cCol  = mix( vec3(0.58, 0.72, 0.88), vec3(1.15, 1.06, 0.96), sLit );
            refCol = mix( refCol, cCol, cMask * 0.86 );
        }
    }

    // Coarse 4-tap reflected mountain & bankside canopy silhouette (ZERO-guarded for Mesa V3D)
    float landMask = 0.0;
    vec3  landCol  = vec3( 0.04, 0.16, 0.06 );
    float tRef = 22.0;
    for( int i=ZERO; i<4; i++ )
    {
        vec3  rp = pos + wref * tRef;
        float th = terrainHeightLow( rp.xz );
        float hasTrees = smoothstep( kWaterLevel + 4.0, kWaterLevel + 11.0, th );
        float surfH = th + 15.0 * hasTrees;
        float hit = smoothstep( surfH + 14.0, surfH - 6.0, rp.y );
        if( hit > landMask )
        {
            float distK = smoothstep( 40.0, 280.0, tRef );
            float ridgeLit = clamp( 0.38 + 0.62 * smoothstep( 320.0, 460.0, th ), 0.24, 1.0 );
            float sunK = mix( 0.40 + 0.75 * sha1, ridgeLit, distK );
            vec3  nearCanopy = vec3( 0.04, 0.19, 0.06 ) * sunK;
            vec3  farHill    = vec3( 0.14, 0.30, 0.11 ) * sunK;
            // Only apply reflection-path haze here (camera-to-water fog is applied after shading)
            vec3  c = fogRainforest( mix( nearCanopy, farHill, distK ), rp, tRef * 0.65 );
            landCol  = mix( landCol, c, (hit - landMask) / max(hit, 0.001) );
            landMask = hit;
        }
        tRef *= 2.65;
    }

    refCol = mix( refCol, landCol, landMask * 0.92 );
    float bankBounce = shore * 0.52 * (1.0 - landMask);
    refCol = mix( refCol, vec3( 0.04, 0.15, 0.06 ) * (0.55 + 0.65 * sha1), bankBounce );
    return refCol;
}

//------------------------------------------------------------------------------------------
// main image making function
//------------------------------------------------------------------------------------------

void mainImage( out vec4 fragColor, in vec2 fragCoord )
{
    vec2 p = (2.0*fragCoord - iResolution.xy) / iResolution.y;
    
    //----------------------------------
    // setup (per-run random landscape, river heading, and safe terrain-following camera)
    //----------------------------------
    initRunSeed();

    float time  = iTime;
    float camV  = 6.0 - 3.2 * time;
    float camU  = streamCenterU( camV ) - 10.0 * sin( 0.03 * time );
    float lookV = camV - 95.0;
    float lookU = mix( camU, streamCenterU( lookV ), 0.65 );

    vec2  camXZ  = gRiverRotInv * vec2( camU, camV );
    vec2  lookXZ = gRiverRotInv * vec2( lookU, lookV );
    float camFloor  = max( kWaterLevel, terrainHeightLow( camXZ ) );
    float lookFloor = max( kWaterLevel, terrainHeightLow( lookXZ ) );

    vec3 ro = vec3( camXZ.x,  max( 420.0, camFloor  + 100.0 ), camXZ.y );
    vec3 ta = vec3( lookXZ.x, max( 403.0, lookFloor + 83.0  ), lookXZ.y );

    // ray (slightly wider FOV for 1:1 square matrix)
    mat3 ca = setCamera( ro, ta, 0.0 );
    vec3 rd = ca * normalize( vec3(p,1.35));

	float resT = 2000.0;

    //----------------------------------
    // sky
    //----------------------------------

    vec3 col = renderSky( ro, rd );


    //----------------------------------
    // raycast terrain and tree envelope
    //----------------------------------
    {
    const float tmax = 2000.0;
    int   obj = 0;
    vec2 t = raymarchTerrain( ro, rd, 15.0, tmax );
    if( t.x>0.0 )
    {
        resT = t.x;
        obj = 1;
    }

    // Analytic intersection with the valley water surface
    if( rd.y < -0.0001 )
    {
        float tw = (kWaterLevel - ro.y) / rd.y;
        if( tw > 15.0 && tw < tmax && (t.x < 0.0 || tw < t.x) )
        {
            resT = tw;
            obj = 3;
        }
    }

    //----------------------------------
    // raycast trees, if needed (near/mid LOD where 7.5-unit crowns span >= 1px)
    //----------------------------------
    float hei = 0.72, mid = 0.5, displa = 0.0;
    
    if( t.y>0.0 && t.y<420.0 )
    {
        float tf = t.y;
        float tfMax = (resT<tmax)?resT:tmax;
        for(int i=ZERO; i<12; i++) 
        { 
            vec3  pos = ro + tf*rd; 
            float dis = treesMap( pos, tf, hei, mid, displa); 
            if( dis<(0.0018*tf) ) break;
            tf += dis;
            if( tf>tfMax ) break;
        }
        if( tf<tfMax )
        {
            resT = tf;
            obj = 2;
        }
    }

    //----------------------------------
    // shade
    //----------------------------------
    if( obj>0 )
    {
        vec3 pos  = ro + resT*rd;
        vec3 epos = pos + vec3(0.0,4.8,0.0);

        float sha1  = terrainShadow( pos+vec3(0,0.02,0), kSunDir, 0.02 );
        //sha1 *= smoothstep(-0.3,0.0,cloudsShadowFlat(epos, kSunDir));
        sha1 *= smoothstep(-0.325,-0.075,cloudsShadowFlat(epos, kSunDir));
        
        #ifndef LOWQUALITY
        float sha2  = treesShadow( pos+vec3(0,0.02,0), kSunDir );
        #endif

        vec3 tnor = (obj==3) ? vec3(0.0, 1.0, 0.0) : terrainNormal( pos.xz );
        vec3 nor;
        
        // Distant hills (resT >= 420) where mist softens sub-pixel trees:
        // promote gentle slopes to pre-filtered forest canopy, keep steep cliffs and banks as terrain.
        float farForest = (obj==1 && resT>=420.0 && pos.y > kWaterLevel + 9.0) ? smoothstep(0.55, 0.70, tnor.y) : 0.0;
        if( farForest > 0.5 ) obj = 2;

        vec3 speC = vec3(1.0);
        //----------------------------------
        // terrain & narrow sandy bank
        //----------------------------------
        if( obj==1 )
        {
            float hAboveWater = pos.y - kWaterLevel;
            float bankMask = (1.0 - smoothstep( 2.0, 8.0, hAboveWater )) * smoothstep( 0.30, 0.68, tnor.y );
            float wetMask  = 1.0 - smoothstep( 0.0, 2.2, hAboveWater );

            // distance-attenuated bump map to avoid far cliff shimmer (softened on sandy bank)
            float bumpAtt = (1.0 - smoothstep(200.0, 900.0, resT)) * (1.0 - 0.75*bankMask);
            nor = tnor;
            if( bumpAtt > 0.01 )
                nor = normalize( tnor + bumpAtt*0.8*(1.0-abs(tnor.y))*0.8*fbmd_5( (pos-vec3(0,600,0))*0.15*vec3(1.0,0.2,1.0) ).yzw );

            col = vec3(0.18,0.12,0.10)*.85;

            col = 1.0*mix( col, vec3(0.1,0.1,0.0)*0.2, smoothstep(0.7,0.9,nor.y) );

            // Narrow wet-to-dry river sand bank along the shoreline
            float sandVar = 0.88 + 0.24 * noise( pos.xz * 0.25 );
            vec3  drySand = vec3(0.32, 0.25, 0.14) * sandVar;
            vec3  wetSand = vec3(0.14, 0.11, 0.06) * sandVar;
            col = mix( col, mix( drySand, wetSand, wetMask ), bankMask );

            float dif = clamp( dot( nor, kSunDir), 0.0, 1.0 ); 
            dif *= sha1;
            #ifndef LOWQUALITY
            dif *= sha2;
            #endif

            float bac = clamp( dot(normalize(vec3(-kSunDir.x,0.0,-kSunDir.z)),nor), 0.0, 1.0 );
            // Lift ambient floor in the low valley so shadowed riverbanks stay rich instead of black
            float foc = clamp( (pos.y/2.0-125.0)/150.0, 0.26, 1.0 );
            float dom = clamp( 0.5 + 0.5*nor.y, 0.0, 1.0 );
            vec3  lin  = 1.0*0.24*mix(0.15*vec3(0.1,0.2,0.12),vec3(0.7,0.9,1.4)*2.6,dom)*foc;
                  lin += 1.0*7.8*vec3(1.0,0.9,0.8)*dif;        
                  lin += 1.0*0.32*vec3(1.1,1.0,0.9)*bac*foc;
            speC = vec3(4.0)*dif*smoothstep(20.0,0.0,abs(pos.y/2.0-310.0)-20.0)*bumpAtt;
            speC += vec3(0.45, 0.42, 0.35)*dif*bankMask*wetMask*(1.0 - smoothstep(150.0, 450.0, resT));

            col *= lin;
        }
        //----------------------------------
        // animated stream water
        //----------------------------------
        else if( obj==3 )
        {
            float bedY = terrainMap( pos.xz ).x;
            float waterDepth = max( kWaterLevel - bedY, 0.0 );
            float shore = exp( -waterDepth * 0.34 );

            // 2 low-frequency LUT noise taps scrolling slowly downstream in river-local space
            float ripAtt = (1.0 - smoothstep( 110.0, 460.0, resT )) * 0.075;
            float wt = mod( iTime, 4096.0 );
            vec2  rpos = gRiverRot * pos.xz;
            float r1 = noise( rpos * 0.095 + vec2( 0.0, wt * 0.42 ) );
            float r2 = noise( rpos * 0.165 + vec2( wt * 0.14, wt * 0.65 ) );
            vec2  ripXZ = gRiverRotInv * vec2( (r1 - 0.5*r2) * ripAtt, (r2 + 0.5*r1) * ripAtt );
            nor = normalize( vec3( ripXZ.x, 1.0, ripXZ.y ) );

            vec3  wref  = reflect( rd, nor );
            wref.y      = abs( wref.y );
            float wfre  = pow( clamp( 1.0 + dot( nor, rd ), 0.0, 1.0 ), 2.2 );
            float reflK = mix( 0.44, 0.92, wfre ) * (1.0 - 0.48 * shore);

            // Procedural reflection map: sky, live drifting clouds, and mountain/canopy silhouette
            vec3  refCol = renderWaterReflection( pos, wref, resT, sha1, shore );

            // Translucent shallow teal-amber transitioning to deeper jade-blue toward center
            vec3  shallowCol = vec3( 0.24, 0.27, 0.13 );
            vec3  deepCol    = vec3( 0.02, 0.15, 0.17 );
            vec3  waterBody  = mix( deepCol, shallowCol, shore ) * (0.45 + 0.90 * sha1);

            col = mix( waterBody, refCol, reflK );

            // Subtle shoreline edge highlight
            float edgeFoam = smoothstep( 0.90, 1.0, shore ) * (1.0 - smoothstep( 150.0, 420.0, resT ));
            col = mix( col, vec3( 0.44, 0.48, 0.42 ) * (0.6 + 0.4*sha1), edgeFoam * 0.28 );

            // Warm sun specular glitter (distance-softened to prevent 192x192 shimmer)
            float specAtt = 1.0 - smoothstep( 160.0, 560.0, resT );
            float sunGlint = pow( clamp( dot( wref, kSunDir ), 0.0, 1.0 ), 26.0 ) * sha1 * specAtt;
            col += sunGlint * vec3( 1.8, 1.45, 0.90 );
            speC = vec3( 0.35, 0.30, 0.22 ) * sha1 * specAtt;
        }
        //----------------------------------
        // trees (distance-filtered LOD to prevent sub-pixel flicker on 192x192)
        //----------------------------------
        else //if( obj==2 )
        {
            float treeLod = smoothstep(160.0, 420.0, resT);
            float leafAO  = 1.0;

            if( treeLod < 0.99 )
            {
                vec3 gnor = treesNormal( pos, resT );
                nor = normalize( mix(gnor, tnor, treeLod) + 1.6*tnor );

                // Distance-attenuated 3D analytical foliage bump map (fine clusters, subtle depth)
                float leafAtt = 1.0 - smoothstep( 65.0, 195.0, resT );
                if( leafAtt > 0.01 )
                {
                    vec3 bp = (pos - vec3(0.0, 600.0, 0.0)) * 0.72;
                    vec4 bn = noised( bp );
                    float fineAtt = 1.0 - smoothstep( 55.0, 130.0, resT );
                    if( fineAtt > 0.01 )
                    {
                        vec4 bn2 = noised( bp * 1.65 + vec3(11.3, 7.1, 3.7) );
                        bn.x   += 0.35 * fineAtt * bn2.x;
                        bn.yzw += 0.40 * fineAtt * bn2.yzw;
                    }
                    nor = normalize( nor + 0.36 * leafAtt * bn.yzw );
                    leafAO = mix( 1.0, clamp( 0.88 + 0.16 * bn.x, 0.72, 1.08 ), leafAtt );
                }
            }
            else
            {
                nor = tnor;
            }

            // --- lighting ---
            float rawOcc = clamp(hei,0.0,1.0) * (1.0 - 0.55*displa) * leafAO;
            // Low-frequency Nyquist-safe canopy macro texture for distant hills (zero flicker)
            float farOcc = 0.64 + 0.18*fbm_4( pos.xz*0.035 );
            float occ = mix( rawOcc, farOcc, treeLod );
            float dif = clamp( 0.15 + 0.85*dot( nor, kSunDir), 0.0, 1.0 ); 
            dif *= sha1;
            if( dif>0.0001 )
            {
                float a = clamp( 0.5+0.5*dot(tnor,kSunDir), 0.0, 1.0);
                a = a*a;
                a *= occ;
                a *= 0.6;
                a *= smoothstep(60.0,220.0,resT);
                // tree shadows with fake transmission (soft penumbra + lifted shadow floor)
                float sha2 = 0.78;
                #ifdef LOWQUALITY
                if( treeLod < 0.99 )
                {
                    float rawSha = treesShadow( pos+kSunDir*0.25, kSunDir );
                    sha2 = mix( mix(0.45, 1.0, rawSha), 0.78, treeLod );
                }
                #endif
                dif *= a+(1.0-a)*sha2;
            }
            float dom = clamp( 0.5 + 0.5*nor.y, 0.0, 1.0 );
            float bac = clamp( 0.5+0.5*dot(normalize(vec3(-kSunDir.x,0.0,-kSunDir.z)),nor), 0.0, 1.0 );                 
            float fre = clamp(1.0+dot(nor,rd),0.0,1.0);

            // --- lights (balanced tropical sun + lush sky fill without neon-yellow clipping) ---
            vec3 lin  = 7.4*vec3(1.08,1.04,0.72)*dif*occ*(1.35-0.35*smoothstep(0.0,180.0,resT));
                 lin += 0.78*mix(0.14*vec3(0.06,0.22,0.08),vec3(0.50,0.95,0.92),dom*occ);
                 lin += 0.14*vec3(0.95,1.0,0.85)*bac*occ;
                 lin += 0.55*vec3(0.80,1.0,0.75)*pow(fre,5.0)*occ*(1.0-smoothstep(120.0,260.0,resT));
            // soft low-glare tree specular to prevent shimmer
            speC = dif*vec3(1.0,1.1,1.2)*0.30*(1.0-smoothstep(60.0,240.0,resT));

            // --- material (deep tropical emerald canopy + sunlit emergent crowns + subtle blooms) ---
            float brownAreas = fbm_4( pos.zx*0.015 );
            vec3 speciesCol = vec3(0.08, 0.20, 0.06);                   // rich deep emerald canopy
            if( mid > 0.96 )      speciesCol = vec3(0.32, 0.24, 0.04);  // occasional golden flowering crown
            else if( mid > 0.72 ) speciesCol = vec3(0.18, 0.26, 0.05);  // sunlit olive-emerald emergent giant
            else if( mid > 0.44 ) speciesCol = vec3(0.06, 0.22, 0.09);  // cool jade mid-tier crown
            col = mix( speciesCol, vec3(0.14, 0.23, 0.07), treeLod );
            col = mix( col, vec3(0.20,0.17,0.03)*0.85, 0.45*smoothstep(0.1,0.35,brownAreas)*smoothstep(0.5,0.8,tnor.y) );
            col *= 1.0-0.38*smoothstep(400.0,700.0,pos.y);
            col *= lin;
        }

        // spec
        vec3  ref = reflect(rd,nor);            
        float fre = clamp(1.0+dot(nor,rd),0.0,1.0);
        float spe = 3.0*pow( clamp(dot(ref,kSunDir),0.0, 1.0), 9.0 )*(0.05+0.95*pow(fre,5.0));
        col += spe*speC;

        col = fogRainforest(col, pos, resT);
    }
    }



    float isCloud = 0.0;
    //----------------------------------
    // clouds
    //----------------------------------
    {
        vec4 res = renderClouds( ro, rd, 0.0, resT, resT, fragCoord );
        col = col*(1.0-res.w) + res.xyz;
        isCloud = res.w;
    }

    //----------------------------------
    // final
    //----------------------------------
    
    // sun glare    
    float sun = clamp( dot(kSunDir,rd), 0.0, 1.0 );
    col += 0.25*vec3(0.8,0.4,0.2)*pow( sun, 4.0 );
 

    // gamma
    //col = sqrt( clamp(col,0.0,1.0) );
    col = pow( clamp(col*1.1-0.02,0.0,1.0), vec3(0.4545) );

    // contrast
    col = col*col*(3.0-2.0*col);            
    
    // color grade    
    col = pow( col, vec3(1.0,0.92,1.0) );   // soft green
    col *= vec3(1.02,0.99,0.9 );            // tint red
    col.z = col.z+0.1;                      // bias blue
    
    // vignette (integrated from Shadertoy Image pass)
    vec2 q = fragCoord / iResolution.xy;
    col *= 0.5 + 0.5*pow( 16.0*q.x*q.y*(1.0-q.x)*(1.0-q.y), 0.05 );

    fragColor = vec4( col, 1.0 );
}
