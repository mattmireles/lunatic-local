#include <libproc.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <mach/mach.h>
#include <unistd.h>
#include <stdio.h>
#include <sys/wait.h>
#include <time.h>
static void samplemem(int pid){
 vm_statistics64_data_t vm={0};
 mach_msg_type_number_t n=HOST_VM_INFO64_COUNT;
 host_statistics64(mach_host_self(),HOST_VM_INFO64,(host_info64_t)&vm,&n);
 struct rusage_info_v4 r={0};
 if(pid) proc_pid_rusage(pid,RUSAGE_INFO_V4,(rusage_info_t*)&r);
 int p=0;size_t z=sizeof p;
 sysctlbyname("kern.memorystatus_vm_pressure_level",&p,&z,0,0);
 printf("%.3f,%llu,%llu,%llu,%llu,%llu,%u,%llu,%d\n",clock_gettime_nsec_np(CLOCK_REALTIME)/1e9,r.ri_phys_footprint,r.ri_lifetime_max_phys_footprint,r.ri_resident_size, (uint64_t)vm.wire_count*vm_page_size,vm.swapouts,vm.compressor_page_count,vm.swapins,p);fflush(stdout);
}
int main(int argc,char **argv){
 if(argc<3)return 1;
 int out=dup(1);
 if(!freopen(argv[1],"w",stdout))return 2;
 puts("epoch,phys,peak,rss,wired,swapouts,compressed_pages,swapins,pressure");
 samplemem(0);
 int pid=fork(); if(pid==0){dup2(out,1);execvp(argv[2],argv+2);_exit(127);}
 if(pid<0)return 2;
 int status;
 do{samplemem(pid);usleep(100000);}while(waitpid(pid,&status,WNOHANG)==0);
 return WIFEXITED(status)?WEXITSTATUS(status):128+WTERMSIG(status);
}
