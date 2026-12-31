// Many drops at once for training. Physics and joint friction are those of Weng's eval.py; no Python in the inner loop.
#include <math.h>
#include <mujoco/mujoco.h>
#include <omp.h>
#include <string.h>
#define MODELS 4
#define JOINTS 22
static mjModel* models[MODELS];
static double still[MODELS][JOINTS], moving[MODELS][JOINTS], limit[MODELS];

int add_model(int id, const char* path, const double* s, const double* d, double speed) {
  models[id] = mj_loadModel(path, NULL);
  memcpy(still[id], s, sizeof still[id]);
  memcpy(moving[id], d, sizeof moving[id]);
  limit[id] = speed;
  return models[id] != NULL;
}

// Drop k plays rows[k] rows of `targets` from row first[k], 20 ms each, and then keeps the last one.
// out: seconds before the pen touches the floor, turns. trace: position and quaternion of the pen after every
// 20 ms. final: the 29 positions and 28 velocities at the end. qvel, trace and final may be NULL.
void run(int n, const int* model, const double* qpos, const double* qvel, const double* targets, const long* first,
         const int* rows, const int* ticks, double* out, double* trace, long trace_ticks, double* final, int threads) {
#pragma omp parallel num_threads(threads)
  {
    mjModel* own[MODELS] = {0};
    mjData* data[MODELS] = {0};
#pragma omp for schedule(dynamic, 1)
    for (int k = 0; k < n; k++) {
      int id = model[k];
      if (!own[id]) own[id] = mj_copyModel(NULL, models[id]), data[id] = mj_makeData(own[id]);
      mjModel* m = own[id];
      mjData* d = data[id];
      int shape = m->body_geomadr[m->nbody - 1], steps = (int)round(1 / (50 * m->opt.timestep)), down = 0;
      double radius = m->geom_size[3 * shape], half = m->geom_size[3 * shape + 1], turns = 0, up = ticks[k] / 50.0;
      mj_resetData(m, d);
      memcpy(d->qpos, qpos + 29 * k, 29 * sizeof(double));
      if (qvel) memcpy(d->qvel, qvel + 28 * k, 28 * sizeof(double));
      memcpy(m->dof_frictionloss, still[id], sizeof still[id]);
      mj_forward(m, d);
      double* q = d->qpos + JOINTS;
      double x0 = 1 - 2 * (q[5] * q[5] + q[6] * q[6]), y0 = 2 * (q[4] * q[5] + q[3] * q[6]);
      for (int tick = 0; tick < ticks[k] && !down; tick++) {
        const double* row = targets + JOINTS * (first[k] + (tick < rows[k] ? tick : rows[k] - 1));
        for (int j = 0; j < JOINTS; j++) d->ctrl[2 * j] = row[j];
        for (int u = 0; u < steps; u++) {
          for (int j = 0; j < JOINTS; j++) {
            double v = d->qvel[j] / limit[id];
            m->dof_frictionloss[j] = moving[id][j] + (still[id][j] - moving[id][j]) * exp(-v * v);
          }
          mj_step(m, d);
          double x = 1 - 2 * (q[5] * q[5] + q[6] * q[6]), y = 2 * (q[4] * q[5] + q[3] * q[6]);
          double z = 2 * (q[4] * q[6] - q[3] * q[5]);
          if (!(q[2] - radius * sqrt(fmax(0, 1 - z * z)) - half * fabs(z) > 0)) {
            up = (tick * steps + u + 1) * m->opt.timestep, down = 1;
            break;
          }
          turns += x0 * y - y0 * x, x0 = x, y0 = y;
        }
        for (int w = 0; w < mjNWARNING; w++)
          if (d->warning[w].number) up = tick / 50.0, turns = 0, down = 1;
        if (trace && tick < trace_ticks) memcpy(trace + 7 * (k * trace_ticks + tick), q, 7 * sizeof(double));
      }
      out[2 * k] = up, out[2 * k + 1] = turns / (2 * mjPI);
      if (final) memcpy(final + 57 * k, d->qpos, 29 * sizeof(double)), memcpy(final + 57 * k + 29, d->qvel, 28 * sizeof(double));
    }
    for (int i = 0; i < MODELS; i++)
      if (own[i]) mj_deleteData(data[i]), mj_deleteModel(own[i]);
  }
}
