// Dump the untouched sensor mosaic (full raw area) to 16-bit PGM and print metadata.
#include <libraw/libraw.h>
#include <cstdio>
#include <vector>
#include <string>
#include <algorithm>
int main(int c,char**v){ if(c<3) return 2; LibRaw r; int e;
 if((e=r.open_file(v[1]))||(e=r.unpack())){printf("%s ERR %s\n",v[1],libraw_strerror(e));return 1;}
 auto&s=r.imgdata.sizes; auto*p=r.imgdata.rawdata.raw_image;
 if(!p){printf("%s no single-channel mosaic\n",v[1]);return 1;}
 int W=s.raw_width,H=s.raw_height,st=s.raw_pitch/2,mx=0; std::vector<unsigned char>o((size_t)W*H*2);
 for(int y=0;y<H;y++)for(int x=0;x<W;x++){int q=p[(size_t)y*st+x];mx=std::max(mx,q);size_t i=((size_t)y*W+x)*2;o[i]=q>>8;o[i+1]=q&255;}
 FILE*f=fopen(v[2],"wb");
 int P=r.imgdata.idata.filters==9?6:r.imgdata.idata.filters?2:1; std::string cf;
 for(int y=0;y<P;y++)for(int x=0;x<P;x++){int cy=((y-(int)s.top_margin)%P+P)%P,cx=((x-(int)s.left_margin)%P+P)%P;int k=P==1?0:r.COLOR(cy,cx);cf+=char('0'+(k==3?1:k));}
 fprintf(f,"P5\n"); if(P>1) fprintf(f,"# cfa %d %s\n",P,cf.c_str()); /* a sensor without colour filters has no such line, as in the output of unpack */ fprintf(f,"%d %d\n65535\n",W,H);printf("cfa %d %s ",P,cf.c_str());bool ok=fwrite(o.data(),1,o.size(),f)==o.size();ok&=!fclose(f);
 auto&C=r.imgdata.color;
 printf("%s %d %d vis %d %d +%d +%d max %d black %u white %u iso %.0f filters %08x bps %u\n",v[2],W,H,s.width,s.height,s.left_margin,s.top_margin,mx,C.black+C.cblack[0],C.maximum,r.imgdata.other.iso_speed,r.imgdata.idata.filters,C.raw_bps);
 return ok?0:1;}
