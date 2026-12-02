#import <Foundation/Foundation.h>
#include "turbocider/turbocider.h"
#include "../../native/core/json_keys.hpp"
#include "capabilities.hpp"
#include "rpc_page_numbers.hpp"
#include "library_inventory.hpp"
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/stat.h>
#include <sys/file.h>
#include <fcntl.h>
#include <unistd.h>
#include <spawn.h>
#include <sys/wait.h>
#include <poll.h>
#include <csignal>
#include <cerrno>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <map>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <stdexcept>
#include <iostream>
#include <vector>
extern char **environ;
namespace {
volatile std::sig_atomic_t stopping=0;
void stop_service(int){stopping=1;}
std::string encode(id object) {NSData *data=[NSJSONSerialization dataWithJSONObject:object options:NSJSONWritingSortedKeys error:nil];if(!data)throw std::runtime_error("cannot encode response");return {(const char*)data.bytes,data.length};}
id decode(const std::string& text) {return [NSJSONSerialization JSONObjectWithData:[NSData dataWithBytes:text.data() length:text.size()] options:0 error:nil];}
std::string take(char *text){if(!text)return {};std::string value(text);tc_string_free(text);return value;}
void check(bool condition,const char *message){if(!condition)throw std::invalid_argument(message);}
std::string field(NSDictionary *object,NSString *key){
    check([object isKindOfClass:NSDictionary.class],"RPC must be object");
    id value=object[key];
    if(![value isKindOfClass:NSString.class] || [value length]==0)
        throw std::invalid_argument(std::string(key.UTF8String)+" must be a nonempty string");
    const char *bytes=[value UTF8String];
    check(bytes && strlen(bytes)==[value lengthOfBytesUsingEncoding:NSUTF8StringEncoding],
          "embedded NUL is not allowed in RPC string fields");
    return bytes;
}
constexpr size_t rpc_max_bytes=1048576;
std::string validate_rpc(NSDictionary *request);
NSDictionary *parse_rpc(const std::string &text) {
    check(text.size()<=rpc_max_bytes,"RPC request exceeds 1 MiB");
    // Preserve the wire representation until duplicate and escaped keys have
    // been checked; a Foundation dictionary would already have folded them.
    tc::reject_duplicate_json_keys(text);
    id request=decode(text);
    if(!request)request=tc_service::decode_exact_jobs_envelope(text);
    check([request isKindOfClass:NSDictionary.class],"RPC must be a valid JSON object");
    if(validate_rpc(request)=="jobs") tc_service::validate_page_number_tokens(text);
    return request;
}
std::string validate_rpc(NSDictionary *request) {
    const auto name=field(request,@"action");
    NSDictionary *schema=nil;
    for(NSDictionary *action in tc_service_capabilities()[@"actions"])
        if([action[@"name"] isEqual:request[@"action"]]) {schema=action[@"input_schema"];break;}
    check(schema!=nil,"unknown action");
    NSDictionary *properties=schema[@"properties"];
    for(NSString *key in request)
        if(!properties[key])throw std::invalid_argument("unknown RPC field: "+std::string(key.UTF8String));
    for(NSString *key in schema[@"required"])
        if(!request[key])throw std::invalid_argument("missing RPC field: "+std::string(key.UTF8String));
    for(NSString *key in properties) {
        id value=request[key];if(!value)continue;
        NSDictionary *property=properties[key];NSString *type=property[@"type"];
        if([type isEqual:@"string"]) {(void)field(request,key);}
        else if([type isEqual:@"object"]) {
            if(![value isKindOfClass:NSDictionary.class])
                throw std::invalid_argument(std::string(key.UTF8String)+" must be object");
        } else if([type isEqual:@"integer"]) {
            check([value isKindOfClass:NSNumber.class] &&
                  CFGetTypeID((__bridge CFTypeRef)value)!=CFBooleanGetTypeID(),
                  "RPC page fields must be integers, not booleans or strings");
            const double number=[value doubleValue];
            if(!std::isfinite(number) || number!=std::floor(number) ||
               number<[property[@"minimum"] doubleValue] ||
               number>[property[@"maximum"] doubleValue])
                throw std::invalid_argument(std::string(key.UTF8String)+" is outside the supported integer range");
        } else if(type) throw std::invalid_argument("unsupported RPC envelope field type");
    }
    return name;
}
std::string read_text(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream.good()) return {};
    return {std::istreambuf_iterator<char>(stream),
            std::istreambuf_iterator<char>()};
}
std::string final_line(std::string text) {
    while (!text.empty() &&
           (text.back() == '\n' || text.back() == '\r' ||
            text.back() == ' ' || text.back() == '\t'))
        text.pop_back();
    auto start = text.find_last_of("\r\n");
    return start == std::string::npos ? text : text.substr(start + 1);
}
struct LtxServiceRequest {
    bool matches = false;
    bool audio = false;
    bool memory_constrained = false;
    std::string residency;
};
LtxServiceRequest inspect_ltx_request(NSDictionary *request) {
    LtxServiceRequest result;
    if (![request isKindOfClass:NSDictionary.class] ||
        ![request[@"model"] isKindOfClass:NSString.class] ||
        ![request[@"model"] isEqual:@"ltx-2.5-distilled"])
        return result;
    result.matches = true;
    NSString *residency = nil;
    NSInteger version = request[@"schema_version"] ?
        [request[@"schema_version"] integerValue] : 1;
    if (version == 2) {
        NSDictionary *execution = [request[@"execution"] isKindOfClass:NSDictionary.class] ?
            request[@"execution"] : @{};
        if ([execution[@"residency"] isKindOfClass:NSString.class])
            residency = execution[@"residency"];
        NSArray *outputs = [request[@"outputs"] isKindOfClass:NSArray.class] ?
            request[@"outputs"] : @[];
        NSDictionary *output = outputs.count &&
            [outputs[0] isKindOfClass:NSDictionary.class] ? outputs[0] : @{};
        if ([output[@"audio"] isKindOfClass:NSNumber.class])
            result.audio = [output[@"audio"] boolValue];
        NSDictionary *memory =
            [execution[@"memory_constrained"] isKindOfClass:NSDictionary.class] ?
                execution[@"memory_constrained"] : @{};
        if ([memory[@"enabled"] isKindOfClass:NSNumber.class])
            result.memory_constrained = [memory[@"enabled"] boolValue];
    } else {
        if ([request[@"residency"] isKindOfClass:NSString.class])
            residency = request[@"residency"];
        if ([request[@"audio"] isKindOfClass:NSNumber.class])
            result.audio = [request[@"audio"] boolValue];
        NSDictionary *memory =
            [request[@"memory_constrained"] isKindOfClass:NSDictionary.class] ?
                request[@"memory_constrained"] : @{};
        if ([memory[@"enabled"] isKindOfClass:NSNumber.class])
            result.memory_constrained = [memory[@"enabled"] boolValue];
    }
    if (residency) result.residency = residency.UTF8String;
    return result;
}
bool external_ltx_request(NSDictionary *request) {
    auto value = inspect_ltx_request(request);
    /* Component-staged LTX requests run in a disposable worker so the
     * post-denoise Video/Audio VAE finalizer can exec into a clean MLX
     * process.  Audio used to be excluded here, which left the daemon's
     * MPSGraph allocator resident and made Video VAE decode 3–5x slower. */
    return value.matches && !value.memory_constrained &&
        value.residency == "component_staged";
}

struct LtxServiceRoute {
    bool external_worker = false;
    bool resident_candidate = false;
    std::string name = "native_session";
};

LtxServiceRoute route_ltx_plan(NSDictionary *plan) {
    LtxServiceRoute route;
    if (![plan isKindOfClass:NSDictionary.class] ||
        ![plan[@"model"] isEqual:@"ltx-2.5-distilled"])
        return route;
    NSString *residency = [plan[@"residency"] isKindOfClass:NSString.class] ?
        plan[@"residency"] : @"";
    NSDictionary *memory =
        [plan[@"memory_policy"] isKindOfClass:NSDictionary.class] ?
            plan[@"memory_policy"] : nil;
    const bool constrained = memory && [memory[@"enabled"] boolValue];
    if (constrained) {
        /* The current constrained LTX adapter is admitted in the daemon
         * process. A disposable worker is not eligible until parent+child
         * envelopes and ACK handoff are implemented. */
        route.name = "memory_constrained_native_session";
        return route;
    }
    if ([residency isEqual:@"component_staged"]) {
        route.external_worker = true;
        route.name = "disposable_worker";
    } else if ([residency isEqual:@"resident"] &&
               ![plan[@"audio"] boolValue]) {
        const char *enabled = std::getenv(
            "TURBOCIDER_LTX_RESIDENT_CANDIDATE");
        if (enabled && std::strcmp(enabled, "1") == 0) {
            route.resident_candidate = true;
            route.name = "resident_session";
        }
    }
    return route;
}
bool resident_ltx_candidate_request(NSDictionary *request) {
    const char *enabled = std::getenv("TURBOCIDER_LTX_RESIDENT_CANDIDATE");
    if (!enabled || std::strcmp(enabled, "1") != 0) return false;
    auto value = inspect_ltx_request(request);
    /* The resident candidate intentionally keeps the native Transformer,
     * Gemma, MPSGraph and MLX objects in one daemon Session.  Component-
     * staged requests, including audio, use the disposable worker instead so
     * finalization can cross a real process boundary. */
    return value.matches && value.residency == "resident" && !value.audio;
}
struct File {int fd=-1;~File(){if(fd>=0)close(fd);}};
struct Job {
    NSMutableDictionary *value;
    bool cancellation=false;
    bool external_worker=false;
    bool resident_candidate=false;
    bool route_resolved=false;
    bool terminal_save_pending=false;
    bool terminal_receipt_saved=false;
    std::chrono::steady_clock::time_point persisted{};
};
class Service {
    std::string directory_;
    std::string executable_;
    std::filesystem::path ltx_conditioning_cache_;
    std::map<std::string,Job> jobs_;
    std::deque<std::string> pending_;
    std::mutex mutex_;
    std::condition_variable available_;
    std::thread worker_;
    bool closing_=false;
    tc_engine *engine_=nullptr;
    pid_t active_child_=-1;
    std::string loaded_,active_;
    static void write_job_record(NSDictionary *record, const std::string& path, const char *failure) {
        const auto text = encode(record);
        check([[NSData dataWithBytes:text.data() length:text.size()] writeToFile:@(path.c_str())
              options:NSDataWritingAtomic error:nil], failure);
    }
    NSMutableDictionary *read_job_record(NSString *name) const {
        NSData *data = [NSData dataWithContentsOfFile:[@(directory_.c_str()) stringByAppendingPathComponent:name]];
        if (!data) return nil;
        id record = [NSJSONSerialization JSONObjectWithData:data options:NSJSONReadingMutableContainers error:nil];
        return [record isKindOfClass:NSDictionary.class] ? record : nil;
    }
    std::string terminal_receipt_path(const std::string& id) const {
        return directory_ + "/." + id + ".terminal";
    }
    void persist(Job& job) {
        write_job_record(job.value, directory_ + "/" + field(job.value, @"id") + ".json", "cannot persist job state");
        job.persisted=std::chrono::steady_clock::now();
    }
    void persist_terminal(Job& job) {
        [job.value removeObjectForKey:@"storage_error"];
        try {
            persist(job);
            job.terminal_save_pending = false;
            if (job.terminal_receipt_saved) {
                ::unlink(terminal_receipt_path(field(job.value, @"id")).c_str());
                job.terminal_receipt_saved = false;
            }
        } catch (const std::exception& e) {
            job.terminal_save_pending = true;
            std::string failure = e.what();
            if (!job.terminal_receipt_saved) {
                try {
                    write_job_record(job.value, terminal_receipt_path(field(job.value, @"id")),
                                     "cannot persist terminal recovery receipt");
                    job.terminal_receipt_saved = true;
                } catch (const std::exception& receipt_error) {
                    failure += "\n";
                    failure += receipt_error.what();
                }
            }
            job.value[@"storage_error"] = @(failure.c_str());
        }
    }
    static void event(const char *text,void *opaque) noexcept {
        auto self=static_cast<Service*>(opaque);
        @autoreleasepool {try {
            std::lock_guard<std::mutex> lock(self->mutex_);auto& job=self->jobs_.at(self->active_);
            if(job.cancellation)tc_engine_cancel(self->engine_);
            job.value[@"progress"]=decode(text)?:@{};
            if(std::chrono::steady_clock::now()-job.persisted>std::chrono::seconds(1))self->persist(job);
        }catch(...){tc_engine_cancel(self->engine_);}}
    }
    int run_ltx_worker(const std::string& model_path,
                       const std::string& request,
                       std::string& response,
                       std::string& failure) {
        auto template_path = std::filesystem::path(directory_) / ".ltx-worker-XXXXXX";
        std::string template_text = template_path.string();
        std::vector<char> mutable_path(template_text.begin(), template_text.end());
        mutable_path.push_back('\0');
        int request_fd = ::mkstemp(mutable_path.data());
        if (request_fd < 0) {
            failure = "cannot create LTX worker request: " +
                std::string(std::strerror(errno));
            return 1;
        }
        auto request_path = std::filesystem::path(mutable_path.data());
        auto error_path = request_path.string() + ".stderr";
        ::fchmod(request_fd, 0600);
        size_t offset = 0;
        while (offset < request.size()) {
            ssize_t count = ::write(request_fd, request.data() + offset,
                                    request.size() - offset);
            if (count > 0) { offset += static_cast<size_t>(count); continue; }
            if (count < 0 && errno == EINTR) continue;
            ::close(request_fd);
            std::error_code ignored; std::filesystem::remove(request_path, ignored);
            failure = "cannot write LTX worker request";
            return 1;
        }
        ::close(request_fd);

        int output_pipe[2] = {-1, -1};
        if (::pipe(output_pipe) != 0) {
            std::error_code ignored; std::filesystem::remove(request_path, ignored);
            failure = "cannot create LTX worker output pipe: " +
                std::string(std::strerror(errno));
            return 1;
        }
        posix_spawn_file_actions_t actions;
        posix_spawn_file_actions_init(&actions);
        posix_spawn_file_actions_adddup2(&actions, output_pipe[1], STDOUT_FILENO);
        posix_spawn_file_actions_addclose(&actions, output_pipe[0]);
        posix_spawn_file_actions_addclose(&actions, output_pipe[1]);
        posix_spawn_file_actions_addopen(&actions, STDERR_FILENO,
                                         error_path.c_str(),
                                         O_WRONLY | O_CREAT | O_TRUNC, 0600);
        std::vector<std::string> arguments = {
            executable_, "ltx-worker", model_path, request_path.string()
        };
        std::vector<char*> argv;
        for (auto& argument : arguments) argv.push_back(argument.data());
        argv.push_back(nullptr);
        std::vector<std::string> environment;
        for (char **entry = environ; entry && *entry; ++entry) {
            std::string value(*entry);
            if (value.starts_with("TURBOCIDER_LTX_EXEC_FINALIZER=") ||
                value.starts_with("TURBOCIDER_LTX_CONDITIONING_CACHE_DIR="))
                continue;
            environment.push_back(std::move(value));
        }
        environment.emplace_back("TURBOCIDER_LTX_EXEC_FINALIZER=1");
        environment.emplace_back("TURBOCIDER_LTX_CONDITIONING_CACHE_DIR=" +
                                 ltx_conditioning_cache_.string());
        std::vector<char*> envp;
        for (auto& value : environment) envp.push_back(value.data());
        envp.push_back(nullptr);
        pid_t child = -1;
        int spawn_status = ::posix_spawn(&child, executable_.c_str(), &actions,
                                         nullptr, argv.data(), envp.data());
        posix_spawn_file_actions_destroy(&actions);
        ::close(output_pipe[1]);
        if (spawn_status != 0 || child <= 0) {
            ::close(output_pipe[0]);
            std::error_code ignored; std::filesystem::remove(request_path, ignored);
            ignored.clear(); std::filesystem::remove(error_path, ignored);
            failure = "cannot spawn LTX worker: " +
                std::string(std::strerror(spawn_status));
            return 1;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            active_child_ = child;
        }
        int status = 0;
        bool termination_sent = false;
        bool force_sent = false;
        bool waited_for_child = false;
        std::chrono::steady_clock::time_point termination_time{};
        for (;;) {
            pid_t waited = ::waitpid(child, &status, WNOHANG);
            if (waited == child) { waited_for_child = true; break; }
            if (waited < 0 && errno == EINTR) continue;
            if (waited < 0) {
                failure = "cannot wait for LTX worker: " +
                    std::string(std::strerror(errno));
                break;
            }
            bool cancel = false;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                auto found = jobs_.find(active_);
                cancel = closing_ || (found != jobs_.end() && found->second.cancellation);
            }
            if (cancel && !termination_sent) {
                ::kill(child, SIGTERM);
                termination_sent = true;
                termination_time = std::chrono::steady_clock::now();
            } else if (cancel && !force_sent &&
                       std::chrono::steady_clock::now() - termination_time >
                           std::chrono::seconds(2)) {
                ::kill(child, SIGKILL);
                force_sent = true;
            }
            ::usleep(10000);
        }
        if (!waited_for_child) {
            ::kill(child, SIGKILL);
            while (::waitpid(child, &status, 0) < 0 && errno == EINTR) {}
        }
        std::string captured;
        char buffer[4096];
        for (;;) {
            ssize_t count = ::read(output_pipe[0], buffer, sizeof(buffer));
            if (count > 0) { captured.append(buffer, static_cast<size_t>(count)); continue; }
            if (count < 0 && errno == EINTR) continue;
            break;
        }
        ::close(output_pipe[0]);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (active_child_ == child) active_child_ = -1;
        }
        auto worker_error = final_line(read_text(error_path));
        std::error_code ignored; std::filesystem::remove(request_path, ignored);
        ignored.clear(); std::filesystem::remove(error_path, ignored);
        bool cancelled = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto found = jobs_.find(active_);
            cancelled = closing_ || (found != jobs_.end() && found->second.cancellation);
        }
        if (cancelled) return 2;
        if (!failure.empty()) return 1;
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            failure = worker_error.empty() ?
                "LTX worker exited with status " + std::to_string(status) :
                worker_error;
            return 1;
        }
        while (!captured.empty() &&
               (captured.back() == '\n' || captured.back() == '\r' ||
                captured.back() == ' ' || captured.back() == '\t'))
            captured.pop_back();
        if (captured.empty()) {
            failure = "LTX worker returned no result";
            return 1;
        }
        response = std::move(captured);
        return 0;
    }
    void run() {
        for(;;){@autoreleasepool {
            std::unique_lock<std::mutex> lock(mutex_);available_.wait(lock,[&]{return closing_||!pending_.empty();});if(closing_)break;
            active_=pending_.front();pending_.pop_front();auto& job=jobs_.at(active_);
            if(job.cancellation){active_.clear();continue;}
            job.value[@"state"]=@"running";
            auto request=encode(job.value[@"request"]);auto path=field(job.value,@"model_path");
            auto model=field(job.value[@"request"],@"model");auto identity=model+"\n"+path;
            bool external_worker=job.route_resolved ? job.external_worker :
                external_ltx_request(job.value[@"request"]);
            bool resident_candidate=job.route_resolved ?
                job.resident_candidate :
                resident_ltx_candidate_request(job.value[@"request"]);
            // Every native model can reuse the service-owned engine. This
            // does not promise weight residency or a conditioning-cache hit.
            bool session_reuse=!external_worker &&
                engine_ != nullptr && loaded_ == identity;
            char *error=nullptr,*result=nullptr;int status=0;
            try {
                if(external_worker)
                    job.value[@"progress"]=@{@"schema_version":@1,
                        @"phase":@"external_worker",@"completed":@0,
                        @"total":@1};
                persist(job);
            } catch (const std::exception& e) {
                job.value[@"state"] = @"failed";
                job.value[@"error"] = @(e.what());
                persist_terminal(job);
                active_.clear();
                continue;
            }
            if(external_worker){tc_engine_free(engine_);engine_=nullptr;loaded_.clear();}
            else if(!engine_ || loaded_!=identity){
                // A failed replacement must not leave the previous identity
                // attached to a freed engine and block a later retry.
                tc_engine_free(engine_);engine_=nullptr;loaded_.clear();
                status=tc_engine_create_model(
                    model.c_str(),path.c_str(),&engine_,&error);
                if(!status)loaded_=identity;
            }
            lock.unlock();
            std::string worker_response,worker_failure;
            if(!status){
                if(external_worker)status=run_ltx_worker(path,request,worker_response,worker_failure);
                else status=tc_engine_generate(engine_,request.c_str(),event,this,&result,&error);
            }
            auto response=take(result),failure=take(error);
            if(!worker_response.empty())response=std::move(worker_response);
            if(!worker_failure.empty())failure=std::move(worker_failure);
            lock.lock();
            job.value[@"state"]=status==0?@"succeeded":status==2?@"cancelled":@"failed";
            if(!response.empty()){
                id decoded=decode(response);
                if(decoded)job.value[@"result"]=decoded;
                else if(status==0){status=1;job.value[@"state"]=@"failed";failure="worker returned invalid JSON";}
            }
            if(!failure.empty())job.value[@"error"]=@(failure.c_str());
            if (status == 0 && [job.value[@"result"] isKindOfClass:NSDictionary.class]) {
                NSMutableDictionary *result_value =
                    [job.value[@"result"] mutableCopy];
                result_value[@"service_execution_path"] =
                    external_worker ? @"disposable_worker" :
                    (resident_candidate ? @"resident_session" : @"native_session");
                result_value[@"service_session_reused"] = @(session_reuse);
                job.value[@"result"] = result_value;
            }
            persist_terminal(job);
            active_.clear();
        }}
    }
public:
    Service(const std::string& directory,const std::string& executable):
        directory_(directory),executable_(executable) {
        NSError *error=nil;check([NSFileManager.defaultManager createDirectoryAtPath:@(directory.c_str()) withIntermediateDirectories:YES attributes:@{NSFilePosixPermissions:@0700} error:&error],"cannot create service store");
        std::error_code cache_error;
        ltx_conditioning_cache_ = std::filesystem::absolute(
            std::filesystem::path(directory_), cache_error) /
            "ltx-conditioning-cache";
        check(!cache_error, "cannot resolve LTX conditioning cache");
        std::filesystem::create_directories(
            ltx_conditioning_cache_, cache_error);
        check(!cache_error, "cannot create LTX conditioning cache");
        check(::setenv("TURBOCIDER_LTX_CONDITIONING_CACHE_DIR",
                       ltx_conditioning_cache_.c_str(), 1) == 0,
              "cannot configure LTX conditioning cache");
        NSArray<NSString *> *names = [NSFileManager.defaultManager contentsOfDirectoryAtPath:@(directory.c_str()) error:nil];
        for (NSString *name in names) {
            // Service job records have UUID basenames. Backups and notes can coexist with them.
            if (![name.pathExtension isEqual:@"json"] ||
                ![[NSUUID alloc] initWithUUIDString:name.stringByDeletingPathExtension]) continue;
            NSMutableDictionary *value = read_job_record(name);
            if (!value) continue;
            const auto id = field(value, @"id");
            check([name isEqual:@((id + ".json").c_str())], "job file identity mismatch");
            jobs_.emplace(id, Job{value});
        }
        // Replay terminal receipts before marking any unfinished primary records interrupted.
        NSArray<NSString *> *terminal_states = @[@"succeeded", @"cancelled", @"failed"];
        for (NSString *name in names) {
            if (![name hasPrefix:@"."] || ![name.pathExtension isEqual:@"terminal"]) continue;
            NSMutableDictionary *value = read_job_record(name);
            NSString *identifier = value[@"id"];
            if (![identifier isKindOfClass:NSString.class] || identifier.length == 0 ||
                ![name isEqual:[NSString stringWithFormat:@".%@.terminal", identifier]] ||
                ![value[@"schema_version"] isEqual:@1] || ![value[@"state"] isKindOfClass:NSString.class] ||
                ![terminal_states containsObject:value[@"state"]] ||
                ![value[@"created_at"] isKindOfClass:NSNumber.class] ||
                ![value[@"request"] isKindOfClass:NSDictionary.class] ||
                ![value[@"model_path"] isKindOfClass:NSString.class]) continue;
            const auto id = field(value, @"id");
            const auto primary = jobs_.find(id);
            if (primary != jobs_.end()) {
                const auto old = primary->second.value;
                if (![old[@"request"] isEqual:value[@"request"]] || ![old[@"model_path"] isEqual:value[@"model_path"]] ||
                    ![old[@"created_at"] isEqual:value[@"created_at"]]) continue;
                if ([terminal_states containsObject:old[@"state"]]) {
                    ::unlink(terminal_receipt_path(id).c_str());
                    continue;
                }
            }
            Job recovered{value};
            recovered.terminal_save_pending = true;
            recovered.terminal_receipt_saved = true;
            jobs_.insert_or_assign(id, std::move(recovered));
        }
        for (auto& [id, job] : jobs_) {
            const auto value = job.value;
            if ([value[@"service_route"] isKindOfClass:NSString.class]) {
                job.route_resolved = true;
                job.external_worker =
                    [value[@"service_route"] isEqual:@"disposable_worker"];
                job.resident_candidate =
                    [value[@"service_route"] isEqual:@"resident_session"];
            }
            if (job.terminal_save_pending) persist_terminal(job);
            else if ([@[@"queued", @"running", @"cancelling"] containsObject:value[@"state"]]) {
                value[@"state"] = @"interrupted";
                persist(job);
            }
        }
        worker_=std::thread([this]{run();});
    }
    ~Service() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            closing_ = true;
            tc_engine_cancel(engine_);
            if (active_child_ > 0) ::kill(active_child_, SIGTERM);
            for (auto& id : pending_) {
                auto& job = jobs_.at(id);
                if (![job.value[@"state"] isEqual:@"queued"]) continue;
                job.value[@"state"] = @"interrupted";
                try { persist(job); } catch (...) {}
            }
        }
        available_.notify_one();
        worker_.join();
        for (auto& [id, job] : jobs_) {
            if (job.terminal_save_pending) persist_terminal(job);
        }
        tc_engine_free(engine_);
    }
    id rpc(NSDictionary *request, const std::function<bool()> &shouldStop) {
        auto action=validate_rpc(request);
        if(action=="capabilities")return tc_service_capabilities();
        if(action=="models")return decode(take(tc_models_json()));
        if(action=="workflows")return decode(take(tc_workflows_json()));
        if(action=="workflow_request") {
            char *result=nullptr,*error=nullptr;auto text=encode(request[@"input"]);
            auto status=tc_workflow_request_json(text.c_str(),&result,&error);
            auto value=take(result),message=take(error);check(status==0,message.c_str());return decode(value);
        }
        if(action=="image_prepare") {
            // Explicit CPU file preparation runs on serial RPC dispatch, never
            // under the inference/progress mutex. No model is loaded here.
            char *result=nullptr,*error=nullptr;auto text=encode(request[@"input"]);
            auto status=tc_image_prepare_json(text.c_str(),&result,&error);
            auto value=take(result),message=take(error);check(status==0,message.c_str());return decode(value);
        }
        if(action=="installations")return tc_service::library_inventory(executable_,shouldStop);
        if(action=="doctor")return decode(take(tc_system_json()));
        if(action=="plan") {char *result=nullptr,*error=nullptr;auto text=encode(request[@"request"]);auto status=tc_plan_json(text.c_str(),&result,&error);auto value=take(result),message=take(error);check(status==0,message.c_str());return decode(value);}
        if (action == "plan_installation") {
            char *result = nullptr, *error = nullptr;
            const auto text = encode(request[@"request"]), path = field(request, @"model_path");
            const int status = tc_plan_for_installation_json(text.c_str(), path.c_str(), &result, &error);
            const auto value = take(result), message = take(error);
            check(status == 0, message.c_str());
            return decode(value);
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if(action=="service_status") {
            auto model=engine_?loaded_.substr(0,loaded_.find('\n')):std::string();
            return @{@"pid":@(getpid()),@"active_job":@(active_.c_str()),@"history_count":@(jobs_.size()),@"closing":@(closing_),@"session_model":@(model.c_str()),@"session_open":@(engine_!=nullptr),@"external_worker_active":@(active_child_>0)};
        }
        if(action=="submit") {
            check(pending_.size()<32,"job queue is full");check(jobs_.size()<10000,"job history limit reached");
            check([request[@"request"] isKindOfClass:NSDictionary.class],"request must be object");
            NSMutableDictionary *inference=[request[@"request"] mutableCopy];if(!inference[@"model"])inference[@"model"]=@"flux2-klein-4b";
            const auto path = field(request, @"model_path");
            check(!path.empty(), "model path required");
            char *plan = nullptr, *error = nullptr;
            const auto text = encode(inference);
            const auto status = tc_plan_for_installation_json(text.c_str(), path.c_str(), &plan, &error);
            const auto message = take(error), prepared = take(plan);
            check(status == 0, message.c_str());
            id plan_value=decode(prepared);
            /* Route from the effective plan. A constrained request may be
             * normalized from resident/component_staged to streamed, so the
             * original request is not authoritative for process topology. */
            LtxServiceRoute route = route_ltx_plan(plan_value);
            bool external_worker=route.external_worker;
            bool resident_candidate=route.resident_candidate;
            check([plan_value[@"executable"] boolValue] || external_worker ||
                  resident_candidate,"model executor unavailable");
            auto id=std::string(NSUUID.UUID.UUIDString.UTF8String);
            Job job{[@{@"schema_version":@1,@"id":@(id.c_str()),@"state":@"queued",@"created_at":@(NSDate.date.timeIntervalSince1970),@"model_path":@(path.c_str()),@"request":inference,@"service_route":@(route.name.c_str())} mutableCopy]};
            job.external_worker=external_worker;
            job.resident_candidate=resident_candidate;
            job.route_resolved=true;
            persist(job);jobs_.emplace(id,std::move(job));pending_.push_back(id);available_.notify_one();return @{@"id":@(id.c_str()),@"state":@"queued"};
        }
        if(action=="jobs") {
            int offset=request[@"offset"]?[request[@"offset"] intValue]:0;
            int limit=request[@"limit"]?[request[@"limit"] intValue]:20;
            check(offset>=0&&limit>0&&limit<=100,"invalid history page");
            NSMutableArray *values=[NSMutableArray array];for(auto& [id,job]:jobs_)[values addObject:job.value];
            [values sortUsingComparator:^NSComparisonResult(NSDictionary *a,NSDictionary *b){return [b[@"created_at"] compare:a[@"created_at"]];}];
            NSUInteger start=std::min(NSUInteger(offset),values.count),count=std::min(NSUInteger(limit),values.count-start);
            NSArray *page = [values subarrayWithRange:NSMakeRange(start,count)];
            for (NSDictionary *record in page) {
                auto& job = jobs_.at(field(record, @"id"));
                if (job.terminal_save_pending) persist_terminal(job);
            }
            return decode(encode(@{@"jobs":page,@"total":@(values.count),@"next_offset":start+count<values.count?@(start+count):[NSNull null]}));
        }
        auto id=field(request,@"id");auto found=jobs_.find(id);check(found!=jobs_.end(),"unknown job");auto& job=found->second;
        if(action=="cancel") {
            if([@[@"queued",@"running",@"cancelling"] containsObject:job.value[@"state"]]){
                if (active_ == id) {
                    job.cancellation = true;
                    job.value[@"state"] = @"cancelling";
                    if (active_child_ > 0) ::kill(active_child_, SIGTERM);
                    else tc_engine_cancel(engine_);
                    persist(job);
                } else {
                    NSString *previous = job.value[@"state"];
                    job.value[@"state"] = @"cancelled";
                    try { persist(job); }
                    catch (...) {
                        job.value[@"state"] = previous;
                        throw;
                    }
                    std::erase(pending_, id);
                }
            }
        }else check(action=="status","unknown action");
        if (job.terminal_save_pending) persist_terminal(job);
        return decode(encode(job.value));
    }
};
sockaddr_un address(const char *path){sockaddr_un a{};a.sun_family=AF_UNIX;check(strlen(path)<sizeof(a.sun_path),"socket path too long");strcpy(a.sun_path,path);return a;}
std::string receive(int fd,size_t maximum=rpc_max_bytes){
    std::string text;char buffer[4096];
    for(;;){
        ssize_t n=read(fd,buffer,sizeof(buffer));check(n>0,"connection ended before newline");
        const char *newline=static_cast<const char*>(memchr(buffer,'\n',size_t(n)));
        const size_t count=newline?size_t(newline-buffer):size_t(n);
        check(count<=maximum-text.size(),"JSON message exceeds the transport size limit");
        text.append(buffer,count);if(newline)return text;
    }
}
void send_all(int fd,const std::string& text){size_t offset=0;while(offset<text.size()){auto n=write(fd,text.data()+offset,text.size()-offset);check(n>0,"connection write failed");offset+=n;}}
void configure(int fd,int seconds=5){int one=1;setsockopt(fd,SOL_SOCKET,SO_NOSIGPIPE,&one,sizeof(one));timeval timeout{seconds,0};setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof(timeout));}
}
int tc_service_main(const char *socket_path,const char *directory,const char *executable) {@autoreleasepool{try {
    pid_t owner=0;
    if(const char *text=std::getenv("TURBOCIDER_SERVICE_PARENT_PID")) {
        char *end=nullptr;long value=std::strtol(text,&end,10);
        check(end&&end!=text&&*end=='\0'&&value>1&&value==getppid(),"invalid or departed service parent");
        owner=static_cast<pid_t>(value);
    }
    check([NSFileManager.defaultManager createDirectoryAtPath:@(directory) withIntermediateDirectories:YES attributes:@{NSFilePosixPermissions:@0700} error:nil],"cannot create service state directory");
    File lock{open((std::string(directory)+"/.service.lock").c_str(),O_CREAT|O_RDWR|O_CLOEXEC|O_NOFOLLOW,0600)};check(lock.fd>=0&&flock(lock.fd,LOCK_EX|LOCK_NB)==0,"service store is locked");
    File socket_lock{open((std::string(socket_path)+".lock").c_str(),O_CREAT|O_RDWR|O_CLOEXEC|O_NOFOLLOW,0600)};
    check(socket_lock.fd>=0&&flock(socket_lock.fd,LOCK_EX|LOCK_NB)==0,"socket belongs to an active service");
    struct stat stale{};
    if(lstat(socket_path,&stale)==0){
        check(S_ISSOCK(stale.st_mode)&&stale.st_uid==geteuid(),"socket path is not an owned Unix socket");
        File probe{socket(AF_UNIX,SOCK_STREAM,0)};auto existing=address(socket_path);
        check(connect(probe.fd,(sockaddr*)&existing,sizeof(existing))!=0&&errno==ECONNREFUSED,"socket is already active");
        check(unlink(socket_path)==0,"cannot remove stale socket");
    }
    auto a=address(socket_path);File server{socket(AF_UNIX,SOCK_STREAM,0)};check(server.fd>=0,"cannot create socket");
    check(bind(server.fd,(sockaddr*)&a,sizeof(a))==0,"cannot bind socket (already running or stale socket)");
    struct SocketPath {const char *path;~SocketPath(){unlink(path);}} cleanup{socket_path};chmod(socket_path,0600);check(listen(server.fd,8)==0,"cannot listen");
    check(executable&&*executable,"service executable path is required");
    Service service(directory,executable);stopping=0;std::signal(SIGINT,stop_service);std::signal(SIGTERM,stop_service);
    std::cout<<"{\"ready\":true}"<<std::endl;
    while(!stopping){tc_service::reap_inventory_children();if(owner&&getppid()!=owner)break;pollfd p{server.fd,POLLIN,0};if(poll(&p,1,200)<=0)continue;File client{accept(server.fd,nullptr,nullptr)};if(client.fd<0)continue;configure(client.fd);
        @autoreleasepool {try{NSDictionary *request=parse_rpc(receive(client.fd));id result=service.rpc(request,[owner]{return stopping||(owner&&getppid()!=owner);});send_all(client.fd,encode(@{@"ok":@YES,@"result":result})+"\n");}catch(const std::exception& e){try{send_all(client.fd,encode(@{@"ok":@NO,@"error":@(e.what())})+"\n");}catch(...){}}}
    }
    tc_service::reap_inventory_children();
    std::signal(SIGINT,SIG_DFL);std::signal(SIGTERM,SIG_DFL);return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}}}
int tc_rpc_main(const char *socket_path,const char *file) {@autoreleasepool{try{
    NSData *data=[NSData dataWithContentsOfFile:@(file)];check(data!=nil,"cannot read RPC request");
    auto payload=parse_rpc(std::string((const char*)data.bytes,data.length));
    auto encoded=encode(payload);check(encoded.size()<=rpc_max_bytes,"RPC request exceeds 1 MiB");
    const bool inventory=[payload[@"action"] isEqual:@"installations"];
    auto a=address(socket_path);File client{socket(AF_UNIX,SOCK_STREAM,0)};check(client.fd>=0,"cannot create socket");configure(client.fd,inventory?12:5);check(connect(client.fd,(sockaddr*)&a,sizeof(a))==0,"cannot connect to service");
    send_all(client.fd,encoded+"\n");std::cout<<receive(client.fd,inventory?tc_service::library_inventory_stdout_max+65536:rpc_max_bytes)<<std::endl;return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}}}
