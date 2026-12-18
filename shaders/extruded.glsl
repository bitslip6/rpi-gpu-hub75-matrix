// https://www.shadertoy.com/view/sfVGDG
/*

    Extruded Fibonacci Zoom
    -----------------------
    
    I like perusing through simple looped animations. The standard single-rectangle
    Fibonacci zoom comes up every now and again -- The most common form consists of a 
    single golden-ratio rectangle subdivided into self similar squares that traverse
    a golden spiral pattern. 
    
    The less common variation involves subdividing the base rectangles in such a way
    as to create a vanishing point in one of the corners. Four of these base rectangles
    are then rotated around one another, effectively creating a vanishing point in the 
    center. This particular example involves the latter arrangement.
    
    Objects exhibiting the required symmetry and self similarity can be used to create 
    infinite fractal zoom effects. From a math and coding perspective, I know how 
    infinite zooms work, but they still really mess with my sense of perception. :)
    
    Most of the Fibonacci zoom effects I see occur in flat 2D form. In fact, I prefer
    them that way. However, just to be different, I've produced this one in extruded 
    traversal form.
    

    
    Related examples:
    
    // I've always been a fan of this example. Elegantly written and
    // presented... which is just another way to say that IQ wrote it. :)
    // Anyway, if you want to understand the Fibonacci zoom effect, 
    // I'd recommend this.
    Golden Ratio and Spiral -- iq
    https://www.shadertoy.com/view/fslyW4
    
    
    // Here's a much cleaner version of the four pronged
    // Fibonacci square zoom. I really like examples like these. 
    fibonacci windmill -- ufffd
    https://www.shadertoy.com/view/tcVBzK
    
    
    Reference:
    
    Golden Spiral
    https://en.wikipedia.org/wiki/Golden_spiral
  
    
*/


// PI and 2PI.
#define PI 3.14159265358979
#define TAU 6.28318530718

// The so-called golden ratio.
#define PHI ((1. + sqrt(5.))/2.)


// Standard 2D rotation formula.
mat2 rot2(in float a){ float c = cos(a), s = sin(a); return mat2(c, s, -s, c); }

// Hash without Sine -- Dave Hoskins
// https://www.shadertoy.com/view/4djSRW
// 1 out, 2 in...
float hash21(vec2 p) {
    p = fract(p*vec2(623.34, 456.21));
    p += dot(p, p + 145.123);
    return fract(p.x*p.y);
}

// A slight variation on one of Dave Hoskins's hash functions,
// which you can find here:
//
// Hash without Sine -- Dave Hoskins
// https://www.shadertoy.com/view/4djSRW
// 1 out, 3 in...
float hash31(vec3 p3)
{
	p3  = fract(p3*vec3(.6031, .5030, .4973));
    p3 += dot(p3, p3.zyx + 43.527);
    return fract((p3.x + p3.y) * p3.z);
}
 

////////////////


// Unsigned distance to the segment joining "a" and "b".
float distLine(vec2 p, vec2 a, vec2 b){

    p -= a; b -= a;
    float h = clamp(dot(p, b)/dot(b, b), 0., 1.);
    return length(p - b*h);
}

 
// IQ's 2D box formula.
float sBoxS(in vec2 p, in vec2 b, in float rf){
  
  vec2 d = abs(p) - b + rf;
  return min(max(d.x, d.y), 0.) + length(max(d, 0.)) - rf;
    
}

// Commutative smooth maximum function. Provided by Tomkh, and taken 
// from Alex Evans's (aka Statix) talk: 
// http://media.lolrus.mediamolecule.com/AlexEvans_SIGGRAPH-2015.pdf
// Credited to Dave Smith @media molecule.
float smax(float a, float b, float k){
    
   float f = max(0., 1. - abs(b - a)/k);
   return max(a, b) + k*.25*f*f;
}



/////////////////////////

// Global scale. Not absolutely necessary to have one, but
// it's here. The ratio doesn't have to be 1 to 1, but I
// think it looks neater this way.
const vec2 gSc = vec2(1, 1);

// Vertex holder. Not used here.
//mat4x2 vP;

// Iteration number and quad number.
int gI, quad;

// Global zoom.
float gZoom;

// Cell coordinates and a final scale value that I've  hacked 
//in at the last minute... I'll tidy up the logic later. :)
vec2 gP, gSc2;

// This is a copy of the direction ray. If you create a pattern that
// relies on rotating coordinates, the direction ray needs to rotate
// in unison. Traversals can be annoying to code sometimes, but the
// benefits are worth the effort.
vec2 svRd;


// The Fibonacci routine. This is very similar to a regular Fibonacci rectangle
// partitioning; The only difference is that four rectangles are joined together
// to give the impression that you're zooming toward a central inflection point.
//
vec3 distField(vec2 p){    
    
    
    // 2D coordinate copy.
    vec2 svP = p;
     
    //Get the quadrant. Clockwise from the bottom left.
    quad = p.x<0.? p.y<0.? 0 : 1 : p.y<0.? 3 : 2;
 
    
    // The following is just some space manipulation to rotate on rectangle
    // around itself four times. Each rectangle is then subdivided to 
    // produce the pattern you see.
    
    // Central coordinate ID, of sorts.
    vec2 ip = vec2(-1, -1)*gSc*.5*vec2(sqrt(5.), 1);
    
    // Rotating space and shifting coordinates..
    p = rot2(PI/2.*float(quad))*p; 
    ip = rot2(-PI/2.*float(quad))*ip;
    
    // Rotating the direction ray to match the rotating coordinates.
    svRd = rot2(PI/2.*float(quad))*svRd; 
     
    // Shifing back.
    p -= vec2(-1, -1)*gSc*.5*vec2(sqrt(5.), 1);
     
 
    // Global cell coordinate copy.
    gP = p;
    
    ////////////
    
    // Subdivsion of rectangles. Because we're used repeat space tricks
    // above, we only need subdivide one rectangle, and not all four.
    
    // Staring scale.
    vec2 sc = gSc;
    
    // Distance variable.
    float d = 1e5; 
 
 
    // Initializing the iteration variable to zero.
    gI = 0;
    
    // Direction and translation variables.
    vec2 dir = vec2(0, 0);    
    vec2 ph2 = vec2(PHI/2., PHI/2. - 1.);
    
    // Subdivision: Perform the minimum you can get away with.
    // This is a pretty common fractal-like subdivision. Partition,
    // rotate, scale, then continue the process. 
    for(int i = 0; i<16; i++){
        
          
      
        // The rectangle (square) distance for this cell.
        vec2 ap = abs(p) - sc/2.;
        float dI = max(ap.x, ap.y);
         

        // If we're inside this rectangle, obtain the distance,
        // then set the required variables, such as scale, local
        // coordinates, ID, vertices, and so forth.
        if(dI<0.){

            
            d = sBoxS(p, sc/2. - .0, sc.x*.2); // Box distance.
            
            gI = i; // Iteration number.
            

            gSc2 = sc; // Overall scale for this object.
            gP = p; // Cell coordinates.
            
            // Vertices. Not used here.
            //vP = mat4x2(vec2(-.5)*sc, vec2(-.5, .5)*sc, 
            //            vec2(.5)*sc, vec2(.5, -.5)*sc);
  
            break;

        }
        
        // If we're not inside the cell we need, keep subdividing.


        // Turn the direction each iteration.
        dir = rot2(PI/2.*float(i%4))*vec2(1, 1);
        dir *= sc*ph2;
        // Translate and rotate the ID to match. 
        ip += rot2(-PI/2.*float(quad))*dir; 
        
        // Quarter spiral turn each iteration.
        ph2 = ph2.yx*vec2(-1, 1);
        
        // Translate.
        p -= dir;


        // Reduce the scale by the golder ratio factor.
        sc /= PHI;
            
 
        ////////////// 
    
    }
    
     
      
    // Return the distance value of the closed rectangular block
    // and it's cell center, which doubles as a unique ID. By the
    // way, you could also return the the tile center and dimensions,
    // if you wished to render other things.
      
    d /= gZoom; 
    
    return vec3(d, ip);
}


////////////////////////////////


// Bidirectional Reflectance Distribution Function (BRDF). 
//
// If you want a quick crash course in BRDF, see the following:
// Microfacet BRDF: Theory and Implementation of Basic PBR Materials
// https://www.youtube.com/watch?v=gya7x9H3mV0&t=730s
//

// Surface geometry function.
float GGX_Schlick(float nv, float rough) {
    //float r = rough; // original
    float r = .5 + .5*rough; // Disney remapping.
    float k = (r*r)/2.;
    float denom = nv*(1. - k) + k;
    return max(nv, .001)/denom;
}

// Specular calculation.
vec3 getSpec(vec3 FS, float nh, float nr, float nl, float rough){

    // Microfacet distribution... Most dominant term.
    // Microfaceted normal distribution function.
    float alpha = pow(rough, 4.);
    float b = (nh*nh*(alpha - 1.) + 1.);
    float D = alpha/(PI*b*b);    
    
    // Geometry self shadowing term.
    // G_Smith calculations.
    float g1_l = GGX_Schlick(nl, rough);
    float g1_v = GGX_Schlick(nr, rough);
    float G = g1_l*g1_v;
    
    // Combining the terms above.
    return FS*D*G/(4.*max(nr, .001))*PI;
}

vec3 getDiff(vec3 FS, float nl, float type){

    // Diffuse calculations.
    vec3 diff = nl*(1. - FS); // If not specular, use as diffuse (optional)
    return diff*(1. - type); // No diffuse for metals.
}

//////////////////////////////////////

 

// Max ray distance.
#define FAR 20.


// Scene object ID.
int objID;


// Tri-Planar blending function: Based on an old Nvidia writeup:
// GPU Gems 3 - Ryan Geiss: http://http.developer.nvidia.com/GPUGems3/gpugems3_ch01.html
vec3 tex3D(sampler2D tex, in vec3 p, in vec3 n){    
    
    // Abosolute normal with a bit of tightning.
    n = max(abs(n), .001); // max(n*n - .1,, 0.001), etc.
    n /= dot(n, vec3(1)); 
    //n /= length(n); 
    
    // Texure samples. One for each plane.
    vec3 tx = texture(tex, p.zy).xyz;
    vec3 ty = texture(tex, p.xz).xyz;
    vec3 tz = texture(tex, p.xy).xyz;
    
    // Multiply each texture plane by its normal dominance factor.... or however you wish
    // to describe it. For instance, if the normal faces up or down, the "ty" texture 
    // sample, represnting the XZ plane, will be used, which makes sense.
    
    // Textures are stored in sRGB (I think), so you have to convert them to linear space 
    // (squaring is a rough approximation) prior to working with them... or something like
    // that. :) Once the final color value is gamma corrected, you should see correct 
    // looking colors.
    return mat3(tx*tx, ty*ty, tz*tz)*n;
} 
 


// IQ's extrusion formula.
float opExtrusion(in float sdf, in float pz, in float h){
    
    vec2 w = vec2( sdf, abs(pz) - h );
  	return min(max(w.x, w.y), 0.) + length(max(w, 0.));

    /*  
    // Slight rounding. A little nicer, but slower.
    const float sf = .004;
    vec2 w = vec2( sdf, abs(pz) - h - sf/2.);
  	return min(max(w.x, w.y), 0.) + length(max(w + sf, 0.)) - sf;
    */
 

}

// Ray origin, ray direction, point on the line, normal. 
float rayLine(vec2 ro, vec2 rd, vec2 p, vec2 n){
   
   // This it trimmed down, and can be trimmed done more, but it isn't
   // a GPU intensive example, so it'll do.
   float s = dot(p - ro, n)/dot(rd, n);
   return s<0. ? 1e8 : s;

}

// Some hacky 2D symbols. I put this together pretty quickly. There'd
// be nicer ways to get the job done, but this will do.
float getLetter(vec2 gP, vec2 gSc2, float val0, float zoom){

    float d;
    
    // Random number.
    float rnd = hash21(vec2(val0) + .22);
    
    float sc = gSc2.x*.1;
    
    if(rnd<.25){
       
       // Box.
       d = sBoxS(gP, vec2(sc), sc*.35);
    
    }
    else if(rnd<.5){
       // Cross.
       d = distLine(abs(gP), vec2(-sc), vec2(sc));//
    }
    else if(rnd<.75){
    
       // Triangle.
       vec2 q = gP;
       mat3x2 pnt; vec2 dir = vec2(0, sc);
       pnt[0] = dir;
       pnt[1] = rot2(-TAU/3.)*dir;
       pnt[2] = rot2(TAU/3.)*dir;
       d = distLine(q, pnt[0], pnt[1]);//
       d = min(d, distLine(q, pnt[1], pnt[2]));
       d = min(d, distLine(q, pnt[2], pnt[0]));
    
    }
    else {
       
       // Circle.
       d = length(gP) - sc;  
   
    }
    
    return abs(d) - .014*zoom;


}
 
vec3 gRd; // Global ray direction.
vec3 gDir; // Global step direction.
float gCD; // Global cell wall distance.
 
// There are too many globals hacked in here. I'll 
// tidy them up later.

// Object distances and stored values.
vec4 vObj, gVal;

// Zoomed based ID value.
float gVal0;

// Object border flag.
int gBord;


// Glow color.
vec3 gGlow;

// The extruded image.
float map(vec3 p3){
    
     
    // Floor.
    float fl = p3.y;  
    
     
    // Fairly standard zoom setup.
    //
    // Cycle time.
    float t = iTime/2.;
    float iT = floor(t); // Number of cycles.  

    // Fractional time component.
    t = t - (iT + .5); 
    
    // We want each object to expand (or contract) to the size of
    // the next object each time that the fractional time scale 
    // loops back to zero.
    float zoom = pow(PHI, t*4.);
   
    // Scale and smoothing factor.
    float sc = 1./4./zoom;
    
    gZoom = sc; // Saving the scale to use elsewhere.
 
    ///////////
    
    // Scaling and translation.
    vec2 p = p3.xz*sc;
    
    
    // Spiral rotation: You can do this elsewhere, but I find
    // this easier.
    mat2 rM = rot2(mod(iTime/4., TAU));
    p *= rM;
 
    // The direction ray.
    svRd = gRd.xz;
    svRd *= rM; // Rotating to match the local rotation.
    
    
     // Scene object.
    vec3 d3 = distField(p);
    float d2 = d3.x; // Distance.
    vec2 id = d3.yz; // ID.
    // Creating some space around the objects.
    d2 += .005;
    
     
    // A random value based on the Fibonacci quadrant 
    // and zoom factor.
    float quadF = float(quad);
    float val = mod(iT*4. + float(gI), 16.)/16.;//
    val += quadF/4.;
    gVal0 = val; // Saving the object ID for later use.
    
    
    
    // Creating some ring symbols. They're a bit of cliche, but they
    // look interesting.
    // 2D leters.
    float ring = getLetter(gP, gSc2, val, gZoom);
    ring /= gZoom; // Factor in the zoom.
    ring = max(ring, d2 + .002); // Cap the ring object to the box.
   
    // CSG on various panels.
    float ew = .01;
    
    // Hollowing out random boxes, then adding the ring object.
    float oD2 = d2;
    float bord = (abs(d2 + ew*2.) - ew*1.);
    d2 = max(d2, -bord);
    gBord = d2<bord? 1 : 0;
    d2 = min(d2, bord);
    if(hash21(vec2(val, 57))<.5){
        d2 = max(d2, -(oD2 + ew*4.));
        
        ring = abs(ring);// - ew/8.;
    }
    else { ring = 1e5; if(-oD2>ew) gBord = 0; }
    
    
    // Giving the 2D objects some depth -- based on the random zoom value.
    float h = .2*gSc2.x/gZoom  + .02;
    float d = opExtrusion(d2, p3.y - h/2., h/2.);
    
    // The ring object.
    ring = opExtrusion(ring, p3.y - h/2., .005);
    
    // Apply glow to the ring objects.
    if(ring<min(d, fl) && ring<.1){
        
        float rnd = hash21(vec2(val, 43));
        vec3 gCol = .5 + .45*cos(TAU*rnd/16. + vec3(0, PI/2.*1.4, PI));
        gCol = mix(gCol, gCol.xzy, length(gP)/gZoom*4.);
        
        gGlow += gCol/(.0035 + ring)/800.;
        
    
    }
    
    
    // Using the 2D distance to distort the face distances.
    if(gBord==0) d += d2*.25;
    else d += max(d2, -.01)*.25;
    
 
    // Minimum cell wall distance. Used as a ray delimiter.
    //
    // Rectangle.
    //
    vec2 n1 = vec2(0, 1); // Top face, or line.
    vec2 n2 = vec2(1, 0); // Righ face, or line.
    
    // If the cell wall is behind ray (or the ray is facing the opposing cell
    // wall, if you prefer), use the normal from the back back cell wall.
    n1 = dot(svRd, n1)<0.? -n1 : n1;
    n2 = dot(svRd, n2)<0.? -n2 : n2;
 
    vec2 ip = d3.yz;
    float t1 = rayLine(gP, svRd, (n1*gSc2*.5), -n1);
    float t2 = rayLine(gP, svRd, (n2*gSc2*.5), -n2);
    gCD = min(t1, t2) + .0005;
    gCD /= gZoom;
  
 
    
    // Save values for later.
    gVal = vec4(d2, id, h);
    
      
    // Object IDs.
    vObj = vec4(fl, d, ring, 1e5);
    
    // Minimum scene distance.
    return min(min(fl, d), ring); 
 
}

 
// Basic raymarcher.
float trace(in vec3 ro, in vec3 rd){

    // Overall ray distance and scene distance.
    //
    // IQ's suggestion: Moving the ray's jump-off point closer to the 
    // surface plane to gain some extra speed, especially when in 
    // fullscreen mode.
    float t = (.5 - ro.y)/rd.y, d;

    t += hash31(ro + rd)*.25; // Jitter.
    
    
    gRd = rd; // Global ray direction.
    gDir = step(0., gRd) - .5; // Step direction.
    
    
    gGlow = vec3(0);

    
    for(int i = min(0, iFrame); i<128; i++){
    
        d = map(ro + rd*t);
        if(abs(d)<.001 || t>FAR) break;
        
        // Limit the ray jump distance to ensure that it
        // doesn't go any further than the next cell.
        t += min(d*.7, gCD); 
    }

    return min(t, FAR);
}


// Normal function. It's not as fast as the tetrahedral calculation, but more symmetrical.
vec3 normal(in vec3 p) {
	
    //return normalize(vec3(m(p + e.xyy) - m(p - e.xyy), m(p + e.yxy) - m(p - e.yxy),	
    //                      m(p + e.yyx) - m(p - e.yyx)));
    
    // This mess is an attempt to speed up compiler time by contriving a break... It's 
    // based on a suggestion by IQ. I think it works, but I really couldn't say for sure.
    float sgn = 1.;
    vec3 e = vec3(.002, 0, 0), mp = e.zzz; // Spalmer's clever zeroing.
    for(int i = min(iFrame, 0); i<6; i++){
		mp.x += map(p + sgn*e)*sgn;
        sgn = -sgn;
        if((i&1)==1){ mp = mp.yzx; e = e.zxy; }
    }
    
    return normalize(mp);
}


// Cheap shadows are hard. In fact, I'd almost say, shadowing particular scenes with 
// limited iterations is impossible... However, I'd be very grateful if someone could 
// prove me wrong. :)
float softShadow(vec3 ro, vec3 rd, vec3 n, float lDist, float k){

    // Initialize the shade and ray distance.
    float shade = 1.;
    float t = 0.; 
 
    // Coincides with the hit condition in the "trace" function. I've added in 
    // a touch of jittering to alleviate banding.
    ro += n*.0015 + rd*hash31(ro + rd + n)*.005;
    
    // IQ's suggestion: It's analogous to moving the ray closer to the
    // surface plane, in order to gain some extra speed.
    lDist = (.25 - ro.y)/rd.y;


    gRd = rd; // Global ray direction.
    gDir = step(0., gRd) - .5; // Step direction.


    // Max shadow iterations - More iterations make nicer shadows, but slow things down. 
    // Obviously, the lowest number to give a decent shadow is the best one to choose. 
    for (int i = min(0, iFrame); i<48; i++){

        float d = map(ro + rd*t);
        shade = min(shade, k*d/t);
        //shade = min(shade, smoothstep(0., 1., k*d/t)); // Thanks to IQ for this tidbit.
       
        
        // Early exit, if necessary.
        if (d<0. || t>lDist) break;       

        // So many options here, and none are perfect: dist += clamp(d, .01, stepDist), etc.
        t += clamp(min(d, gCD), .005, .25); 
        
    }

    // Shadow.
    return max(shade, 0.); 
}


// I keep a collection of occlusion routines... OK, that sounded really nerdy. :)
// Anyway, I like this one. I'm assuming it's based on IQ's original.
float calcAO(in vec3 p, in vec3 n){

	float sca = 3., occ = 0.;
    for( int i = 0; i<6; i++ ){
    
        float hr = .01 + float(i)*.2/6.;        
        float d = map(p + n*hr);
        occ += (hr - d)*sca;
        sca *= .75;
    }
    
    return clamp(1. - occ, 0., 1.);  
}


// The normal function is just an application of the finite (central, forward) 
// difference method. The less used curvature function is a second derivative 
// extension of the former -- In fact, you can derive the curvature function 
// from it.
//
// I think it's technically called a discrete finite difference approximation to 
// the continuous Laplace differential operator? Either way, it gives you the 
// curvature of a surface, which is pretty handy.
//
// Original pixelshader usage (I think?) - Cheap curvature: 
// https://www.shadertoy.com/view/Xts3WM
//
// Other usage: Xyptonjtroz: https://www.shadertoy.com/view/4ts3z2
//
// spr: sample spread, amp: amplitude, offs: offset.
float curve(in vec3 p, in float spr, in float amp, in float offs){

    
    spr /= 450.;
    
    float sgn = 1.;
    vec3 e = vec3(spr, 0, 0); 
    float d = -map(p)*6.;
    for(int i = min(iFrame, 0); i<6; i++){
		d += map(p + sgn*e);
        sgn = -sgn;
        if((i&1)==1){ e = e.zxy; }
    }
    
    // By the way, I take a lot of liberties with this part of the formula. 
    // Dividing by the sample spread squared (e.x*e.x) is technically correct, 
    // but I'll sometimes divide by other things to get the result I want.
    //
    return clamp(d/e.x/e.x*amp/16. + offs, -1., 1.)*.5 + .5;
    //return smoothstep(-1., 1., d/e.x/e.x*amp/16. + offs);

}

 

void mainImage( out vec4 fragColor, in vec2 fragCoord ){

    
    // Screen coordinates.
	vec2 uv = (fragCoord - iResolution.xy*.5)/iResolution.y;
 
    
	// Camera Setup.
    vec3 ro = vec3(0, .8, .6); // Camera position, or ray origin.
	vec3 lk = vec3(0, 0, 0);//vec3(0, -.25, iTime);  // "Look At" position.
 
    // Light positioning.
 	vec3 lp = ro + vec3(.5, .25, 1);// Put it a bit in front of the camera.
	

    // Using the above to produce the unit ray-direction vector.
    float FOV = 1.; // FOV - Field of view.
    vec3 fwd = normalize(lk - ro); // Forward.
    //if(dot(fwd, vec3(fwd.z, 0, -fwd.x))==0.) fwd = normalize(fwd - vec3(0, 0, .00001));
    vec3 rgt = normalize(cross(vec3(0, 1, 0), fwd));// Right. 
    // "right" and "forward" are perpendicular normals, so the result is normalized.
    vec3 up = cross(fwd, rgt); // Up.
    
    // Camera.
    //mat3 mCam = mat3(rgt, up, fwd);
    // rd - Ray direction.
    //vec3 rd = mCam*normalize(vec3(uv, 1./FOV));//
    vec3 rd = normalize(uv.x*rgt + uv.y*up + fwd/FOV);
    
      
    // Raymarch to the scene.
    float t = trace(ro, rd);
    
    // Save the object ID.
    
    // Object ID.
    objID = 0; 
    float minDist = 1e5;
    // Sorting more objects.
    for(int i = 0; i<4; i++){
       if(vObj[i]<minDist){
           minDist = vObj[i];
           objID = i;
       }
    }
    
    
    // Zoom and cell coordinates.
    float svZoom = gZoom;
    vec2 svP = gP;
  
    // Object scale.
    vec2 svSc = gSc2;
    // Object values, like 2D face distance and ID.
    vec4 svVal = gVal;
    
    // Zoom based ID.
    float svVal0 = gVal0;
    
    // Quad, iteration number, and border variable.
    int svQuad = quad;
    int svGI = gI;
    int svBord = gBord;
    
    // Glow.
    vec3 svGlow = gGlow;
   
	
    // Initiate the scene color to black.
	vec3 col = vec3(0);
	
	// The ray has effectively hit the surface, so light it up.
	if(t < FAR){
        
  	
    	// Surface position and surface normal.
	    vec3 sp = ro + rd*t;
        vec3 sn = normal(sp);
        
        
        
        // Light direction vector.
	    vec3 ld = lp - sp;

        // Distance from respective light to the surface point.
	    float lDist = max(length(ld), .001);
    	
    	// Normalize the light direction vector.
	    ld /= lDist;

         
        // Shadows and ambient self shadowing.
    	float sh = softShadow(sp, ld, sn, lDist, 16.);
    	float ao = calcAO(sp, sn); // Ambient occlusion.
       
        // Scene curvature.
        float spr = 1.5, ampC = 1., offs = .0;
        float crv = curve(sp, spr, ampC, offs);
        
        // There's a bit of fakery involved here. Normally, you'd save the glow 
        // value after performing the raymarching calculations. However, here we're
        // doing it after curvature or shadows, which produces a faux shadowy glow 
        // effect. I don't use it often, but sometimes it works well.
	    svGlow = gGlow;  
        
        
	    // Light attenuation, based on the distances above.
	    float atten = 1./(1. + lDist*.05);

            
        // Obtaining the texel color. 
	    vec3 texCol = vec3(1); 
        
       
        //float sf = 1.5/iResolution.y;
        //float ew = .005;
        
        vec2 txP = svP;///svCir.z;
         
        
        // Material properties.
        float type = .8;//ns2*.1;
        float rough = .25;//ns*.4 + .1;
        float fresRef = .5;
      
        // Texture coordinates.
        vec2 tUV = svP/svSc;//svP/svSc;
        vec3 txN = sn;
        // Rotating the texture to match the distance function.
        mat2 rM = rot2(mod(PI/2.*float(svQuad), TAU));
        rM *= rot2(mod(iTime/4., TAU));
        txN.xz *= rM;
        
        // Texture value.
        vec3 tx;
         
        if(objID==1 || objID==2){
            

            // Object color.
            
            // Texture coordinate preparations.
            float txY = sp.y - svVal.w;
            txY *= svZoom/svSc.x/2.;           
            vec2 ip = svVal.yz;
            vec3 txP = vec3(tUV.x, txY, tUV.y);
            tx = tex3D(iChannel0, txP/2. + .0, txN);

            // Texture based roughness value. 
            float gr = dot(tx, vec3(.299, .587, .114));
            rough = gr*2.;
            
            // Object base color.
            float rnd = hash21(vec2(svVal0, 43));
            //texCol = .5 + .45*cos(TAU*rnd/10. + vec3(0, PI/2., PI));
            texCol = vec3(.14 + rnd*.04)*vec3(1.05, 1, .95).zyx;
            
            
            // Border color. 
            if(svBord == 1){
               texCol = vec3(.55, .5, .45).zyx*.3;
 
            }
            
            // Glowing character base color,
            if(objID==2){
                
                texCol = vec3(1);
            
            }
            
            // Applying the texture.
            texCol *= tx;
              
            // Dark edges. Not needed.
            //float eD = abs(svVal.x*svZoom) - .0001;
            //texCol = mix(texCol, vec3(0), 1. - smoothstep(0., .001, eD));
   
        }
        else {
            
            // The glowing character floor.
            float txY = (sp.y) - svVal.w;
            txY *= svZoom/svSc.x/2.;           
            
            // Texturing.
            vec3 txP = vec3(tUV.x, txY, tUV.y);
            tx = tex3D(iChannel0, txP/2. + .5, txN);
            
            // Overall color.
            texCol *= tx*.2;             
           
        }
        
        /////////////////        
        
        // Backscatter.
        float bac = clamp(dot(sn, -normalize(vec3(ld.x, 0, ld.z))), 0., 1.);
        texCol += texCol*vec3(1, .15, .1)*bac*5.;
       
        // Ambient light.
        //
	    // Quick Lighting Tech - blackle
        // https://www.shadertoy.com/view/ttGfz1
        // Studio and outdoor.
        //float amb = pow(length(sin(sn*2.)*.5 + .5)/sqrt(3.), 2.);
        float amb = length(sin(sn*2.)*.5 + .5)/sqrt(3.)*smoothstep(-1., 1., sn.y); 
 
       
///////////////


        // Standard BRDF dot product calculations.
        vec3 h = normalize(ld - rd); // Half vector.
        float ndl = dot(sn, ld);
        float nr = clamp(dot(sn, -rd), 0., 1.); // Leaving it here.
        float nl = clamp(ndl, 0., 1.);
        float nh = clamp(dot(sn, h), 0., 1.);
        float vh = clamp(dot(-rd, h), 0., 1.); 
        // Fresnel related.
        vec3 f0 = vec3(.16*(fresRef*fresRef)); 
        // For metals, the base color is used for F0.
        f0 = mix(f0, texCol, type);
        vec3 FS = f0 + (1. - f0)*pow(1. - vh, 5.); // Fresnel-Schlick reflected light term.

        // BRDF style specular and diffuse calculations. There is so little
        // extra work involved, but the lighting quality is much better.
        vec3 spec = getSpec(FS, nh, nr, nl, rough);
        vec3 diff = getDiff(FS, nl, type);
        float speR = pow(nh, 5.);
  

//////////////////
        
        // Combining the above terms to produce the final color.
        col = texCol*(diff*sh + spec*sh + amb*(sh*.5 + .5));
        
        
        // Curvature shading, for a little extra depth.
        col *= crv*1.5 + .25;
        //col *= 1. - abs(crv - .5)*2.;
        
    
        // Shading.
        col *= ao*atten;
        
        // Cheap specular reflection. 
        vec3 rf = reflect(rd, sn); // Surface reflection.
        // The runtime provides sampler2D channels, not the original Shadertoy
        // cubemap. Approximate it by mapping the reflection onto the 2D image.
        vec2 envUV = vec2(atan(rf.z, rf.x)/TAU + .5,
                          asin(clamp(rf.y, -1., 1.))/PI + .5);
        vec3 rTx = texture(iChannel1, envUV).xyz; rTx *= rTx;
        float rF = objID==1 && svBord==1? 16. : 3.;//.5;
        col += col*speR*rTx*rF; 
        
        // It's sometimes helpful to check things like shadows and AO by themselves.
        //col = vec3(ao);
          
	
	}
    
    // Apply the glow.
    col += svGlow;
    
    // Horizon fog. Not visible here, but provided for completeness.
    col = mix(col, vec3(0), smoothstep(.2, .99, t/FAR));
    
    
    // Subtle vignette.
    uv = fragCoord/iResolution.xy;
    col *= pow(16.*uv.x*uv.y*(1. - uv.x)*(1. - uv.y) , 1./16.);

    
    // Sigmoid tone mapping: Basically, it brings down the really bright 
    // high-frequency lighting.
    //
    // This particular one liner was popularized by XOR, and is a favorite
    // amongst the code-golfing crowd for its obvious low charater count 
    // and reasonble quality.
    col = tanh(col);
    
    // Rough gamma correction.
	fragColor = vec4(pow(max(col, 0.), vec3(1)/2.2), 1);
	
}
