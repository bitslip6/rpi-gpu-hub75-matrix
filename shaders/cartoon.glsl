
// Fast Edge detection by nimitz (twitter: @stormoid)
// https://www.shadertoy.com/view/4s2XRd
// License Creative Commons Attribution-NonCommercial-ShareAlike 3.0 Unported License
// Contact the author for other licensing options

#define EDGE_SIZE 0.14
#define EDGE_SCALE 0.025
#define SMOOTH 0.025

#define ITR 80
#define FAR 40.
#define time iTime
float hash( float n ) { return fract(sin(n)*43758.5453); }

vec3 rotx(vec3 p, float a)
{
    float s = sin(a), c = cos(a);
    return vec3(p.x, c*p.y - s*p.z, s*p.y + c*p.z);
}
vec3 roty(vec3 p, float a)
{
    float s = sin(a), c = cos(a);
    return vec3(c*p.x + s*p.z, p.y, -s*p.x + c*p.z);
}

vec2 map(vec3 p)
{
    vec3 id = floor( (p+3.)/6.0);
    p = mod( p+3., 6.0 ) - 3.;
    float rid = hash(dot(id,vec3(7.,43,113)));
    p = rotx(p,time*1.0+rid+sin(rid*5.+time));
    p = roty(p,time*1.0+rid*1.1);
    
    // Rounded Euclidean box SDF (eliminates L-infinity diagonal normal creases
    // across close-up rounded spheres while preserving cube bevels).
    vec3 qb = abs(p) - 0.45;
    float box = length(max(qb, 0.0)) + min(max(qb.x, max(qb.y, qb.z)), 0.0) - 0.05;
    float d = mix(box, max(length(p)-1., -(length(p)-0.4)), rid);
    return vec2(d*.85,rid);
}


/*	
	Keeping track of min distance, then, when the min distance 
	is both under a given threshold and starts increasing (meaning that
	a fold was just passed) then I mark that pixel as an edge. The min
	distance can then be smoothed allowing for arbitrarily smooth edges.
*/
vec4 march(in vec3 ro, in vec3 rd)
{
    float precis = 0.001;
    float h = precis*2.0;
    vec2 d = vec2(0.,10000.);
    float md = 1.;
    float id = 0.;
    bool stp = false;
    float t_prev = 0.;
    float t_prev2 = 0.;
    float edge_at_fold = EDGE_SIZE;
    for( int i=0; i<ITR; i++ )
    {
        if( abs(h)<precis || d.x>=FAR ) break;
        t_prev2 = t_prev;
        t_prev = d.x;
        d.x += h;
        vec2 res = map(ro+rd*d.x);
        if (!stp)
        {
            float es = min(EDGE_SIZE, max(d.x, 0.25)*EDGE_SCALE);
            if (h < es*2.0 && h < res.x && i>0)
            {
                // Refine the continuous minimum along [t_prev2, d.x] so discrete
                // sphere-tracing steps do not straddle the closest approach.
                float a = t_prev2, b = d.x;
                float m1 = mix(a, b, 0.382);
                float m2 = mix(a, b, 0.618);
                float f1 = map(ro + rd*m1).x;
                float f2 = map(ro + rd*m2).x;
                for (int k = 0; k < 3; k++)
                {
                    if (f1 < f2)
                    {
                        b = m2; m2 = m1; f2 = f1;
                        m1 = mix(a, b, 0.382);
                        f1 = map(ro + rd*m1).x;
                    }
                    else
                    {
                        a = m1; m1 = m2; f1 = f2;
                        m2 = mix(a, b, 0.618);
                        f2 = map(ro + rd*m2).x;
                    }
                }
                float tmin = 0.5*(a + b);
                float rmin = min(h, min(f1, f2));
                float es_min = min(EDGE_SIZE, max(tmin, 0.25)*EDGE_SCALE);
                if (rmin < es_min)
                {
                    md = rmin;
                    edge_at_fold = es_min;
                    stp = true;
                    d.y = tmin;
                }
            }
        }
        h = res.x;
        id = res.y;
    }

    if (d.x < FAR)
    {
        // Polish the hit point so raymarch iteration-count boundaries don't
        // create concentric normal/shading rings on close-up curved surfaces.
        for (int j = 0; j < 4; j++)
        {
            float rh = map(ro + rd*d.x).x;
            d.x += rh;
            if (abs(rh) < 0.00005) break;
        }
    }

    if (stp)
    {
        float sm = min(SMOOTH, edge_at_fold*0.25);
        md = smoothstep(edge_at_fold - sm, edge_at_fold, md);
    }
    else md = 1.;
    return vec4(d, md, id);
}

vec3 normal(in vec3 p, in float d)
{  
    vec2 e = vec2(-1., 1.)*0.003*d;
	return normalize(e.yxx*map(p + e.yxx).x + e.xxy*map(p + e.xxy).x +
					 e.xyx*map(p + e.xyx).x + e.yyy*map(p + e.yyy).x );   
}

void mainImage( out vec4 fragColor, in vec2 fragCoord )
{	
    vec2 q = fragCoord.xy/iResolution.xy;
    vec2 p = -1.0 + 2.0*q;
	p.x*=iResolution.x/iResolution.y;
	vec2 mo = iMouse.xy/iResolution.xy*2.-1.;
    mo = (mo==vec2(-1.))?mo=vec2(0.):mo;
	mo.x *= iResolution.x/iResolution.y;
	
    //camera
    vec3 ro = vec3(4.1,-time*4.,time-0.5);
    vec3 rd = normalize(vec3(p,2.5));
    rd = roty(rd,sin(time*0.4)*0.5+0.9+mo.x);
    rd = rotx(rd,sin(time*0.24+sin(time*1.0)*1.)+0.9);
	
	vec4 rz = march(ro,rd);
	vec3 ligt = normalize( vec3(-.5, 0.2, -0.2) );
    float sun = dot(rd,ligt);
    vec3 bg = vec3(0.5,0.6,.9)*sun*0.4+0.6;
    vec3 col = bg;
    
    if ( rz.x < FAR )
    {
        vec3 pos = ro+rz.x*rd;
        float d = distance(ro,pos);
        vec3 nor= normal(pos,d);
        vec3 h = normalize(ligt - rd);
        col = sqrt(max(col, 0.0));
        col = max(mix(sin(vec3(1,2,3)*rz.w*1.9)*0.5+0.35, col, 0.2), 0.0);
        
        float dif = clamp( dot(nor, ligt), 0., 1.);
        float ndoth = clamp(dot(nor, h), 0., 1.);
        float spe = 1.65*pow(ndoth, 48.) + 0.35*pow(ndoth, 18.);
        float fre = 0.1*pow(clamp(1. + dot(nor, rd), 0., 1.), 2.);
        vec3 brdf = 1.5*vec3(.10, .11, .11);
        brdf += 1.30*dif*vec3(1., .9, .75);
        vec3 spe_col = mix(col, vec3(1., .97, .92), 0.7);
        col = col*brdf + spe_col*spe + fre*col;
    }
    
    col  = mix(col,bg,smoothstep(30.,40.,rz.x)); //Distance fog
    col *= mix(rz.z,1.,smoothstep(30.,40.,rz.y)); //Edges + Fog (using edge-eye distance)
    
    // Luminance-preserving highlight roll-off with smooth C-infinity highlight
    // desaturation toward peak white: preserves orange/yellow hue ratios with
    // zero hard clipping rings or per-channel hue-shift halos.
    col = max(col, 0.0);
    float peak = max(col.r, max(col.g, col.b));
    if (peak > 1e-4)
    {
        float compressed = peak / pow(1.0 + peak*peak*peak, 1.0/3.0);
        col *= compressed / peak;
        float c2 = compressed * compressed;
        col = mix(col, vec3(compressed), 0.25 * c2 * c2);
    }
    col = pow(col, vec3(.8));
	//vignetting from iq
    col *= 0.4 + 0.6*pow( 16.0*q.x*q.y*(1.0-q.x)*(1.0-q.y), 0.2 );

    // Light 10-bit TPDF dither (+/-0.5 LSB at RGB10_A2) so the runtime's
    // fractional Q11.4 PWM-space Bayer+temporal dither receives an unbiased 10-bit feed.
    float n1 = fract(52.9829189 * fract(dot(fragCoord.xy, vec2(0.06711056, 0.00583715))));
    float n2 = fract(52.9829189 * fract(dot(fragCoord.xy + vec2(17.0, 31.0), vec2(0.06711056, 0.00583715))));
    col = clamp(col + (n1 - n2) * (0.5 / 1023.0) * smoothstep(0.0, 0.01, col), 0.0, 1.0);

    fragColor = vec4( col, 1.0 );
}
