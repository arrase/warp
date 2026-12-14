#include <gtest/gtest.h>

#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <string>

namespace {

namespace fs = std::filesystem;

struct CommandResult {
    int exit_code = -1;
    std::string output;
};

CommandResult run_check_script(const fs::path& target_dir) {
    const fs::path script = fs::path(WARPINFER_SOURCE_DIR) / "tools" / "check_cu_includes.sh";

    int pipefd[2];
    if (pipe(pipefd) != 0) {
        return {.exit_code = -1, .output = ""};
    }

    const pid_t pid = fork();
    if (pid == 0) {
        close(pipefd[0]);
        dup2(pipefd[1], STDOUT_FILENO);
        dup2(pipefd[1], STDERR_FILENO);
        close(pipefd[1]);

        std::string script_str = script.string();
        std::string target_str = target_dir.string();
        char* const argv[] = {script_str.data(), target_str.data(), nullptr};
        execv(script_str.c_str(), argv);
        _exit(127);
    }

    close(pipefd[1]);
    std::string output;
    char buf[512];
    for (;;) {
        const ssize_t n = read(pipefd[0], buf, sizeof(buf));
        if (n <= 0) {
            break;
        }
        output.append(buf, static_cast<std::size_t>(n));
    }
    close(pipefd[0]);

    int status = 0;
    waitpid(pid, &status, 0);
    const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return {.exit_code = code, .output = output};
}

class TempTree {
  public:
    TempTree() {
        static std::atomic<int> counter{0};
        root_ = fs::temp_directory_path() / ("warpinfer_cu_inc_" + std::to_string(getpid()) + "_" +
                                             std::to_string(counter.fetch_add(1)));
        fs::create_directories(root_);
    }

    ~TempTree() {
        std::error_code ec;
        fs::remove_all(root_, ec);
    }

    [[nodiscard]] const fs::path& path() const { return root_; }

    void write_file(const fs::path& rel, const std::string& content) const {
        const fs::path full = root_ / rel;
        fs::create_directories(full.parent_path());
        std::ofstream out(full);
        out << content;
    }

  private:
    fs::path root_;
};

TEST(CheckCuIncludesTest, CleanRepoTreePasses) {
    const CommandResult res = run_check_script(fs::path(WARPINFER_SOURCE_DIR));
    EXPECT_EQ(res.exit_code, 0) << res.output;
}

TEST(CheckCuIncludesTest, QuotedCuIncludeFails) {
    TempTree tree;
    tree.write_file("src/kernel.cu", "#include \"other.cu\"\n");

    const CommandResult res = run_check_script(tree.path());
    EXPECT_EQ(res.exit_code, 1);
    EXPECT_NE(res.output.find("kernel.cu:1:"), std::string::npos) << res.output;
}

TEST(CheckCuIncludesTest, AngleBracketCuIncludeFails) {
    TempTree tree;
    tree.write_file("src/kernel.cu", "  #  include <foo.cu>\n");

    const CommandResult res = run_check_script(tree.path());
    EXPECT_EQ(res.exit_code, 1);
    EXPECT_NE(res.output.find("kernel.cu:1:"), std::string::npos) << res.output;
}

TEST(CheckCuIncludesTest, CommentedIncludesAndCuhHeadersPass) {
    TempTree tree;
    tree.write_file("src/clean.cu", "#include \"header.cuh\"\n"
                                    "// #include \"a.cu\"\n"
                                    "/*\n"
                                    " * #include \"a.cu\"\n"
                                    " * #include <b.cu>\n"
                                    " */\n"
                                    "/* #include \"c.cu\" */\n");

    const CommandResult res = run_check_script(tree.path());
    EXPECT_EQ(res.exit_code, 0) << res.output;
}

TEST(CheckCuIncludesTest, IncludeAfterInlineBlockCommentFails) {
    TempTree tree;
    tree.write_file("src/sneaky.cu", "/* comment */ #include \"a.cu\"\n");

    const CommandResult res = run_check_script(tree.path());
    EXPECT_EQ(res.exit_code, 1);
    EXPECT_NE(res.output.find("sneaky.cu:1:"), std::string::npos) << res.output;
}

TEST(CheckCuIncludesTest, CharLiteralWithDoubleQuoteBeforeBlockCommentPasses) {
    TempTree tree;
    tree.write_file("src/char_literal.cu",
                    "char c = '\"'; /*\n"
                    "#include \"commented.cu\"\n"
                    "*/\n"
                    "char q = '\\''; char dq = '\"'; /* #include \"also_commented.cu\" */\n"
                    "int n = 1'000; /*\n"
                    "#include \"digit_sep_commented.cu\"\n"
                    "*/\n");

    const CommandResult res = run_check_script(tree.path());
    EXPECT_EQ(res.exit_code, 0) << res.output;
}

TEST(CheckCuIncludesTest, IgnoredBuildAndVenvDirectoriesPass) {
    TempTree tree;
    tree.write_file("build/gen.cu", "#include \"a.cu\"\n");
    tree.write_file("build-coverage/gen.cu", "#include \"a.cu\"\n");
    tree.write_file("build_debug/gen.cu", "#include \"a.cu\"\n");
    tree.write_file("nested/build/gen.cu", "#include \"a.cu\"\n");
    tree.write_file(".venv/pkg/gen.cu", "#include \"a.cu\"\n");
    tree.write_file("tools/golden/.venv/gen.cu", "#include \"a.cu\"\n");
    tree.write_file("src/ok.cu", "#include \"ok.cuh\"\n");

    const CommandResult res = run_check_script(tree.path());
    EXPECT_EQ(res.exit_code, 0) << res.output;
}

TEST(CheckCuIncludesTest, CuhFileIncludingCuFails) {
    TempTree tree;
    tree.write_file("include/helper.cuh", "#pragma once\n#include \"bad.cu\"\n");

    const CommandResult res = run_check_script(tree.path());
    EXPECT_EQ(res.exit_code, 1);
    EXPECT_NE(res.output.find("helper.cuh:2:"), std::string::npos) << res.output;
}

TEST(CheckCuIncludesTest, LineSplicedIncludeFails) {
    TempTree tree;
    tree.write_file("src/spliced.cu", "// ok\n#include \\\n\"bad.cu\"\n");

    const CommandResult res = run_check_script(tree.path());
    EXPECT_EQ(res.exit_code, 1);
    EXPECT_NE(res.output.find("spliced.cu:2:"), std::string::npos) << res.output;
}

TEST(CheckCuIncludesTest, RawStringLiteralsAreTrackedAccurately) {
    TempTree clean_tree;
    clean_tree.write_file("src/raw_ok.cu", "const char* a = R\"(\n"
                                           "#include \"bad.cu\"\n"
                                           ")\";\n"
                                           "const char* b = R\"delim(\n"
                                           "#include <also_bad.cu>\n"
                                           ")delim\";\n");
    const CommandResult clean_res = run_check_script(clean_tree.path());
    EXPECT_EQ(clean_res.exit_code, 0) << clean_res.output;

    TempTree bad_tree;
    bad_tree.write_file("src/raw_bad.cu", "const char* a = R\"(\" /*)\";\n"
                                          "const char* b = R\"tag(\n"
                                          "\" /*\n"
                                          "#include \"inside.cu\"\n"
                                          ")tag\";\n"
                                          "#include \"bad.cu\"\n");
    const CommandResult bad_res = run_check_script(bad_tree.path());
    EXPECT_EQ(bad_res.exit_code, 1);
    EXPECT_NE(bad_res.output.find("raw_bad.cu:6:"), std::string::npos) << bad_res.output;
    EXPECT_EQ(bad_res.output.find("inside.cu"), std::string::npos) << bad_res.output;
}

} // namespace
