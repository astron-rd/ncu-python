import errno
import re
import subprocess


class NCU:
    metrics_runtime = ["gpu__time_duration.avg"]
    metrics_dram = ["dram__bytes_read.sum", "dram__bytes_write.sum"]
    metrics_op_count_hp = [
        "sm__sass_thread_inst_executed_op_hadd_pred_on.sum",
        "sm__sass_thread_inst_executed_op_hmul_pred_on.sum",
        "sm__sass_thread_inst_executed_op_hfma_pred_on.sum",
    ]
    metrics_op_count_sp = [
        "sm__sass_thread_inst_executed_op_fadd_pred_on.sum",
        "sm__sass_thread_inst_executed_op_fmul_pred_on.sum",
        "sm__sass_thread_inst_executed_op_ffma_pred_on.sum",
    ]
    metrics_op_count_dp = [
        "sm__sass_thread_inst_executed_op_dadd_pred_on.sum",
        "sm__sass_thread_inst_executed_op_dmul_pred_on.sum",
        "sm__sass_thread_inst_executed_op_dfma_pred_on.sum",
    ]
    metrics_op_count_xu = ["smsp__thread_inst_executed_pipe_xu_pred_on.sum"]
    metrics_op_count_tensor = ["sm__inst_executed_pipe_tensor.sum"]

    def __get_metrics(self):
        return ",".join(
            self.metrics_runtime
            + self.metrics_dram
            + self.metrics_op_count_hp
            + self.metrics_op_count_sp
            + self.metrics_op_count_dp
            + self.metrics_op_count_xu
            + self.metrics_op_count_tensor
        )

    def __get_mock_output(self):
        return """
    ------------------------------------------------- ----------- ------------
    Metric Name                                       Metric Unit Metric Value
    ------------------------------------------------- ----------- ------------
    dram__bytes_read.sum                                    Mbyte       688.39
    dram__bytes_write.sum                                   Mbyte        38.30
    gpu__time_duration.avg                                msecond         2.79
    sm__inst_executed_pipe_tensor.sum                        inst     16777216
    sm__sass_thread_inst_executed_op_dadd_pred_on.sum        inst            0
    sm__sass_thread_inst_executed_op_dfma_pred_on.sum        inst            0
    sm__sass_thread_inst_executed_op_dmul_pred_on.sum        inst            0
    sm__sass_thread_inst_executed_op_fadd_pred_on.sum        inst            0
    sm__sass_thread_inst_executed_op_ffma_pred_on.sum        inst            0
    sm__sass_thread_inst_executed_op_fmul_pred_on.sum        inst            0
    sm__sass_thread_inst_executed_op_hadd_pred_on.sum        inst    536870912
    sm__sass_thread_inst_executed_op_hfma_pred_on.sum        inst            0
    sm__sass_thread_inst_executed_op_hmul_pred_on.sum        inst            0
    ------------------------------------------------- ----------- ------------"""

    def __get_mock_output_1(self):
        return """beamFormer (1, 1, 256)x(2, 64, 1), Context 1, Stream 15, Device 0, CC 8.6
      Warning: Data collection happened without fixed GPU frequencies. Profiling results may be inconsistent.
      Section: Command line profiler metrics
      ------------------------------------------------- ----------- -------------
      Metric Name                                       Metric Unit  Metric Value
      ------------------------------------------------- ----------- -------------
      dram__bytes_read.sum                                    Mbyte        649.92
      dram__bytes_write.sum                                   Mbyte        685.45
      gpu__time_duration.avg                                msecond          3.62
      sm__inst_executed_pipe_tensor.sum                        inst             0
      sm__sass_thread_inst_executed_op_dadd_pred_on.sum        inst     1,802,240
      sm__sass_thread_inst_executed_op_dfma_pred_on.sum        inst    32,440,320
      sm__sass_thread_inst_executed_op_dmul_pred_on.sum        inst     9,011,200
      sm__sass_thread_inst_executed_op_fadd_pred_on.sum        inst 2,768,240,640
      sm__sass_thread_inst_executed_op_ffma_pred_on.sum        inst 2,768,240,640
      sm__sass_thread_inst_executed_op_fmul_pred_on.sum        inst 2,770,042,880
      sm__sass_thread_inst_executed_op_hadd_pred_on.sum        inst             0
      sm__sass_thread_inst_executed_op_hfma_pred_on.sum        inst             0
      sm__sass_thread_inst_executed_op_hmul_pred_on.sum        inst             0
      ------------------------------------------------- ----------- ------------"""

    def __get_runtime(self):
        metric = self.metrics_runtime[0].replace(".", "\.")
        pattern = rf"{metric}\s+(\w+)\s+(\d+\.\d+)"
        match = re.search(pattern, self.output)
        unit = match.group(1)
        time = float(match.group(2))
        if unit == "second":
            time *= 1e3
        if unit == "usecond":
            time *= 1e-3
        return time  # in ms

    def __get_ops_fp(self, precision):
        metrics = None

        if precision == "hp":
            metrics = self.metrics_op_count_hp
        if precision == "sp":
            metrics = self.metrics_op_count_sp
        if precision == "dp":
            metrics = self.metrics_op_count_dp

        if not metrics:
            raise RuntimeError(
                f"{precision} is not a valid precision (expected hp, sp or dp)"
            )

        flops = 0
        for metric in metrics:
            metric = metric.replace(".", "\.")
            pattern = re.compile(rf"{metric}\s+inst\s+(\d+(,\d+)*)")
            result = int(re.search(pattern, self.output).group(1).replace(",", ""))
            if "add" in metric or "mul" in metric:
                flops += result
            elif "fma" in metric:
                flops += 2 * result

        return flops

    def __get_ops_xu(self):
        metric = self.metrics_op_count_xu[0]
        metric = metric.replace(".", "\.")
        pattern = re.compile(rf"{metric}\s+inst\s+(\d+(,\d+)*)")
        result = int(re.search(pattern, self.output).group(1).replace(",", ""))
        return result

    def __get_ops_tensor(self):
        metric = self.metrics_op_count_tensor[0]
        metric = metric.replace(".", "\.")
        pattern = re.compile(rf"{metric}\s+inst\s+(\d+(,\d+)*)")
        result = int(re.search(pattern, self.output).group(1).replace(",", ""))
        return result

    def __get_bandwidth(self, mode):
        metric = None
        if mode == "read":
            metric = self.metrics_dram[0]
            assert "read" in metric
        elif mode == "write":
            metric = self.metrics_dram[1]
            assert "write" in metric

        if not metric:
            raise RuntimeError(f"{mode} is not a valid mode (expected read or write)")

        metric = metric.replace(".", "\.")
        pattern = re.compile(rf"{metric}\s+Mbyte\s+(\d+.\d+)")
        try:
            result = float(re.search(pattern, self.output).group(1))
        except AttributeError:
            return 0

        return result

    def __init__(self, cmd, kernel, mock=False):
        self.cmd = cmd
        self.kernel = kernel
        self.mock = mock
        self.output = None

    def run(self):
        if self.mock:
            self.output = self.__get_mock_output()
            return

        metrics = self.__get_metrics()
        cmd = f"ncu -c 1 -k {self.kernel} --clock-control none --metrics {metrics} {self.cmd}"
        try:
            self.output = subprocess.check_output(cmd.split(), universal_newlines=True)
        except subprocess.CalledProcessError:
            print(f"Failed to execute:\n{cmd}")
            exit(errno.EINVAL)

        if not self.kernel in self.output:
            print(f"Could not find kernel '{self.kernel}' in NCU output")
            exit(errno.EINVAL)

    def parse(self):
        if not self.output:
            self.run()

        try:
            runtime = self.__get_runtime()  # ms

            flops_hp = (self.__get_ops_fp("hp") / runtime) * 1e-6  # gops/s
            flops_sp = (self.__get_ops_fp("sp") / runtime) * 1e-6  # gops/s
            flops_dp = (self.__get_ops_fp("dp") / runtime) * 1e-6  # gops/s

            ops_xu = (self.__get_ops_xu() / runtime) * 1e-6  # gops/s

            # get the number of instructions executed in the tensor pipeline
            ops_tensor = self.__get_ops_tensor()
            # according to nsight-compute's SpeedOfLight_HierarchicalTensorRooflineChart.section,
            # each tensor operation counts as 512 regular operations, therefore:
            ops_tensor *= 512
            # finally, convert to gops/s
            ops_tensor = (ops_tensor / runtime) * 1e-6  # gops/s

            mbytes_read = self.__get_bandwidth("read")
            mbytes_written = self.__get_bandwidth("write")
            bandwidth_read = mbytes_read / float(runtime)  # gb/s
            bandwidth_write = mbytes_written / float(runtime)  # gb/s
            bandwidth_total = bandwidth_read + bandwidth_write

            result = {
                "runtime": runtime,
                "flops_hp": flops_hp,
                "flops_sp": flops_sp,
                "flops_dp": flops_dp,
                "ops_xu": ops_xu,
                "ops_tensor": ops_tensor,
                "bandwidth_read": bandwidth_read,
                "bandwidth_write": bandwidth_write,
                "bandwidth_total": bandwidth_total,
            }

            return result
        except Exception as e:
            print("Failed to parse:\n", self.output)
            exit(errno.EINVAL)

    def get_output(self):
        return self.output
