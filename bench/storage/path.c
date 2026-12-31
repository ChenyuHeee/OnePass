/* Read-only model-file experiment. No raw-device reads, writes or register access.
 * Run in a separate process outside the full timed inference sequence. */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#include "weights-check.h"
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <time.h>
#include <unistd.h>

#ifndef FIBMAP
#define FIBMAP 1
#endif
#ifndef FIGETBSZ
#define FIGETBSZ 2
#endif

enum { ROW=504, SECTOR=512, A_ROWS=1040, B_ROWS=1024, WINDOW=66560, SLOT=512*1024 };
_Static_assert(WINDOW%A_ROWS==0 && WINDOW%B_ROWS==0 && WINDOW<=151936, "matched window");
_Static_assert(WINDOW*ROW==33546240 && WINDOW*ROW%4096==0 && B_ROWS*ROW%4096==0, "page cut");

static void require(int ok, const char *why)
{
    if (!ok) {
        fprintf(stderr,"storage error %s errno=%d\n",why,errno);
        exit(EXIT_FAILURE);
    }
}

static double elapsed(void)
{
    struct timespec t;
    require(!clock_gettime(CLOCK_MONOTONIC,&t),"timer");
    return t.tv_sec+t.tv_nsec*1e-9;
}

static double cpu(void)
{
    struct rusage r;
    require(!getrusage(RUSAGE_SELF,&r),"cpu");
    return r.ru_utime.tv_sec+r.ru_stime.tv_sec+(r.ru_utime.tv_usec+r.ru_stime.tv_usec)*1e-6;
}

typedef struct { unsigned long long reads, sectors, ms, writes; } Stat;

static Stat snapshot(void)
{
    Stat s={0};
    unsigned long long ignored;
    FILE *f=fopen("/sys/block/mmcblk0/stat","r");
    if (f) {
        require(fscanf(f,"%llu%llu%llu%llu%llu%llu%llu",&s.reads,&ignored,&s.sectors,&s.ms,
                         &ignored,&ignored,&s.writes)==7,"mmc fields");
        fclose(f);
    }
    return s;
}

/* exFAT statfs reports allocation-unit size. FIBMAP reports filesystem
 * blocks within the partition. Test every cluster boundary and the tail.
 * Never equate a linear LBA run with a particular flash die or erase block. */
static void mapping(int fd, const char *name)
{
    struct stat file;
    struct statfs fs;
    require(!fstat(fd,&file) && !fstatfs(fd,&fs),"file stats");
    printf("file name=%s bytes=%lld statfs_unit=%lu io_hint=%lu\n",name,
           (long long)file.st_size,(unsigned long)fs.f_bsize,(unsigned long)file.st_blksize);
    int block=0;
    errno=0;
    if ((unsigned long)fs.f_type!=0x2011BAB0ul || ioctl(fd,FIGETBSZ,&block)<0 ||
        block<SECTOR || (unsigned long)fs.f_bsize<(unsigned long)block || fs.f_bsize%block || fs.f_bsize>33554432) {
        printf("map name=%s state=unavailable errno=%d\n",name,errno);
        return;
    }
    unsigned long unit=(unsigned long)fs.f_bsize, stride=unit/block;
    unsigned count=(unsigned)(((uint64_t)file.st_size+unit-1)/unit);
    unsigned segments=0, previous=0, first=0, last=0, run=0, longest=0;
    for (unsigned k=0; k<count; ++k) {
        int b=(int)(k*stride);
        if (ioctl(fd,FIBMAP,&b)<0 || b<=0) {
            printf("map name=%s state=unavailable errno=%d\n",name,errno);
            return;
        }
        if (!k) first=(unsigned)b;
        if (!k || previous+stride!=(unsigned)b) {
            ++segments;
            run=0;
        }
        if (++run>longest) longest=run;
        previous=(unsigned)b;
        last=previous;
    }
    int tail=(int)((file.st_size-1)/block);
    unsigned expected=last+tail%stride;
    if (ioctl(fd,FIBMAP,&tail)<0 || tail<=0 || expected!=(unsigned)tail) {
        printf("map name=%s state=inconsistent errno=%d\n",name,errno);
        return;
    }
    printf("map name=%s state=ok block=%d clusters=%u contiguous_runs=%u longest_clusters=%u first_mod_64k=%u\n",
           name,block,count,segments,longest,(first*(unsigned)block)&65535u);
}

/* Direct availability is a finding. A failed, short or corrupt read never
 * contributes an eligible timing. We keep the other cases and their order. */
static void leg(const char *path, unsigned pass, unsigned design, uint64_t base,
                uint8_t *buf[2], const WeightSum *table)
{
    unsigned rows=design==0 ? A_ROWS : B_ROWS;
    int direct=design==2;
    const char *name=design==0 ? "stock" : direct ? "direct" : "aligned";
    int fd=open(path,O_RDONLY|(direct ? O_DIRECT : 0));
    if (fd<0) {
        require(direct,"buffered open");
        printf("io pass=%u design=%s state=open_error errno=%d\n",pass,name,errno);
        return;
    }
    require(!posix_fadvise(fd,0,0,POSIX_FADV_DONTNEED),"cold hint");
    Stat begin=snapshot();
    double wait=0, busy=0, verify=0;
    unsigned calls=0, bad=0, advice=0;
    int problem=0;
    for (unsigned i=0; i<WINDOW; i+=rows) {
        unsigned size=rows*ROW;
        off_t off=(off_t)(base+(uint64_t)i*ROW);
        uint8_t *slot=buf[calls&1u];
        double u=cpu(), start=elapsed();
        ssize_t n=pread(fd,slot,size,off);
        if (n!=(ssize_t)size) {
            problem=n<0 ? errno : EIO;
            break;
        }
        if (!direct && posix_fadvise(fd,off,size,POSIX_FADV_DONTNEED)) ++advice;
        wait+=elapsed()-start;
        busy+=cpu()-u;
        double t=elapsed();
        for (unsigned j=0; j<rows; ++j)
            if (!a7_same_sum(a7_weight_sum(slot+j*ROW,ROW),table[i+j])) ++bad;
        verify+=elapsed()-t;
        ++calls;
    }
    Stat end=snapshot();
    printf("io pass=%u design=%s state=%s errno=%d rows_per_call=%u calls=%u payload=%u"
           " read_s=%.6f cpu_s=%.6f verify_s=%.6f bad_rows=%u advice_errors=%u"
           " mmc_reads=%llu mmc_sectors=%llu mmc_ms=%llu mmc_written=%llu\n",
           pass,name,problem ? "read_error" : bad ? "mismatch" : "ok",problem,rows,calls,calls*rows*ROW,
           wait,busy,verify,bad,advice,end.reads-begin.reads,end.sectors-begin.sectors,
           end.ms-begin.ms,end.writes-begin.writes);
    close(fd);
}

int main(int argc, char **argv)
{
    require(argc==3,"expected compact model and checks");
    setvbuf(stdout,NULL,_IOLBF,0);
    int fd=open(argv[1],O_RDONLY), sums=open(argv[2],O_RDONLY);
    require(fd>=0 && sums>=0,"inputs");
    Layout l=a7_stored_layout(1);
    ModelHeader m;
    CheckHeader h;
    struct stat file;
    require(!fstat(fd,&file) && (uint64_t)file.st_size==l.end &&
            pread(fd,&m,sizeof(m),0)==sizeof(m) && !memcmp(m.magic,A7_COMPACT_MAGIC,8) &&
            m.length==l.end && pread(sums,&h,sizeof(h),0)==sizeof(h) &&
            !memcmp(h.magic,A7_COMPACT_CHECK_MAGIC,8) && h.source_header_hash==m.source_header_hash,"headers");
    size_t size=A7_CHECKS*sizeof(WeightSum);
    WeightSum *table=malloc(size);
    require(table && pread(sums,table,size,sizeof(h))==(ssize_t)size &&
            a7_same_sum(a7_weight_sum(table,(unsigned)size),h.table_sum),"row table");
    mapping(fd,"compact");
    mapping(sums,"checks");
    close(fd);
    close(sums);
    uint8_t *buf[2];
    for (unsigned i=0; i<2; ++i) {
        void *base=NULL;
        require(!posix_memalign(&base,A7_PAGE,SLOT),"slots");
        buf[i]=base;
        memset(base,0x5a,SLOT);
    }
    printf("window offset=%" PRIu64 " rows=%u stride=%u bytes=%u\n",
           l.embedding.offset,WINDOW,ROW,WINDOW*ROW);
    for (unsigned pass=1; pass<=2; ++pass)
        for (unsigned i=0; i<3; ++i)
            leg(argv[1],pass,pass==1 ? i : 2-i,l.embedding.offset,buf,table+A7_CHECKS-A7_VOCAB);
    free(buf[0]);
    free(buf[1]);
    free(table);
    return 0;
}
