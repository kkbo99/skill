"""Own the simulation process independently of the thread waiting for an action."""
import multiprocessing
import os
import signal
import threading


def _serve(connection, factory, output, profile):
    try:
        os.setsid()
        session = factory(output, profile)
        connection.send((True, None))
        try:
            while True:
                request = connection.recv()
                if request is None:
                    break
                op, args, request_id = request
                result = session.call(op, args, request_id=request_id)
                connection.send((result, session.task_id, session.attempts))
        finally:
            session.close()
    except EOFError:
        pass
    except Exception as exc:
        # Initialization errors must reach the constructor. Later faults close the
        # pipe and force an uncertain outcome at the supervisor.
        try:
            connection.send((False, f"{type(exc).__name__}: {exc}"))
        except OSError:
            pass
    finally:
        connection.close()


class SimulationProcess:
    def __init__(self, factory, output, profile):
        ctx = multiprocessing.get_context("spawn")
        self.connection, worker_end = ctx.Pipe()
        self.worker = ctx.Process(target=_serve, args=(worker_end, factory, output, profile),
                                  daemon=True)
        self.state = threading.RLock()
        self.actions = threading.Lock()
        self.reason = None
        self.task_id = None
        self.attempts = 0
        self.worker.start()
        worker_end.close()
        try:
            ready, error = self.connection.recv()
            if not ready:
                raise RuntimeError(error)
        except BaseException:
            self.close()
            raise

    def stop(self, reason):
        # Deliberately independent of actions. Acknowledgement means the native
        # process has exited, even when a multi-step C extension call was active.
        with self.state:
            if self.reason is not None:
                return self.reason
            self.reason = reason
            try:
                # Descendants may outlive a worker that crashed during a request.
                os.killpg(self.worker.pid, signal.SIGKILL)
            except ProcessLookupError:
                if self.worker.is_alive():
                    self.worker.kill()
            self.worker.join()
            return self.reason

    def request(self, op, args, request_id):
        with self.actions:
            with self.state:
                if self.reason:
                    return None
            try:
                self.connection.send((op, args, request_id))
                result, task_id, attempts = self.connection.recv()
                if not isinstance(result, dict):
                    raise ValueError("invalid simulation response")
            except (EOFError, OSError, ValueError):
                self.stop("SimulationStateUncertain")
                return None
            with self.state:
                if self.reason:
                    return None
                self.task_id, self.attempts = task_id, attempts
                return result

    def close(self):
        # Stop an in-flight request without waiting for its action lock.
        if self.actions.acquire(blocking=False):
            try:
                with self.state:
                    if self.worker.is_alive() and not self.reason:
                        try:
                            self.connection.send(None)
                            self.worker.join(timeout=2)
                            if self.worker.exitcode == 0:
                                self.reason = "SimulationClosed"
                        except OSError:
                            pass
            finally:
                self.actions.release()
        self.stop("SimulationClosed")
        with self.actions:
            self.connection.close()
