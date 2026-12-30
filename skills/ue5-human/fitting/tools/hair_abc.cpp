// hair_abc <in.bin> <out.abc>: strands with a width and a colour on every point, as Alembic curves for Unreal's groom importer (which reads groom_color; Blender cannot write it).
// in.bin (drawnhair.py): int32 n, int32 k, then float32 pos[n*k][3] in Unreal cm, width[n*k] in cm, colour[n*k][3] linear. Build: hair_abc.bat
#include <Alembic/AbcCoreOgawa/All.h>
#include <Alembic/AbcGeom/All.h>
#include <cstdio>
#include <vector>
using namespace Alembic; using namespace Alembic::AbcGeom;
int main(int c, char** v) {
    FILE* f = c == 3 ? fopen(v[1], "rb") : nullptr; int32_t h[2]; if (!f || fread(h, 4, 2, f) != 2) return 1;
    size_t n = h[0], m = n * h[1]; std::vector<V3f> p(m), q(m); std::vector<float> w(m);
    if (fread(p.data(), 12, m, f) != m || fread(w.data(), 4, m, f) != m || fread(q.data(), 12, m, f) != m) return 2;
    fclose(f); std::vector<int32_t> num(n, h[1]);
    OArchive a(AbcCoreOgawa::WriteArchive(), v[2]); OCurves o(OObject(a, kTop), "hair"); OCurvesSchema& s = o.getSchema();
    OV3fGeomParam col(s.getArbGeomParams(), "groom_color", false, kVertexScope, 1);
    s.set(OCurvesSchema::Sample(V3fArraySample(p), Int32ArraySample(num), kLinear, kNonPeriodic, OFloatGeomParam::Sample(FloatArraySample(w), kVertexScope)));
    col.set(OV3fGeomParam::Sample(V3fArraySample(q), kVertexScope)); printf("wrote %zu strands\n", n); return 0;
}
